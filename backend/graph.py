"""
LangGraph state and workflow for the Personal Document & Study Assistant.

Flow:
    START → guardrail ──(blocked)──► END
               │
         contextualize  (runs only when chat_history is non-empty)
               │
            router
         ┌─────┴─────┐
         ▼           ▼
     retriever   generate_answer (general_knowledge)
         │
         ▼
  evaluate_retrieval
    ├──(low)──► rewrite_query ──► retriever (max 1 retry)
    └─(ok)───► generate_answer (strict inline [file, p.X] citations) ──► END
"""

import functools
import os
import time
from datetime import datetime
from typing import Any, List, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from backend import config
from backend.guardrail import guardrail_node
from backend.query import (
    evaluate_retrieval_node,
    rewrite_query_node,
    route_after_evaluation,
    route_query,
)
from backend.retrieval import add_neighbor_chunks, get_reranker, should_use_reranker
from backend.vectordb import get_indexed_sources, is_pinecone_configured, query_similar

logger = config.get_logger(__name__)


class ChatState(TypedDict):
    """Shared state passed between steps of the question-answering flow."""

    query: str                       # Original user question (never overwritten)
    search_query: str                # Standalone/rewritten query used for retrieval
    chat_history: list
    enable_reranker: Optional[bool]
    guardrail_result: str            # "pass" | "blocked"
    guardrail_reason: str
    retrieved_docs: List[Document]
    reranker_scores: List[float]
    target_sources: List[str]
    rewritten_query: str
    retrieval_attempts: int
    retrieval_confidence: Optional[float]
    strategy: str                    # "document_search" | "targeted_search" | "general_knowledge"
    source_type: str                 # "local" | "targeted_search" | "general_knowledge" | "guardrail"
    answer: str
    timings: dict
    token_queue: Any                 # Optional queue.Queue for live token streaming


_CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Given the recent conversation and the user's latest message, rewrite the latest message "
        "into a standalone search query by resolving pronouns or references (like 'it', 'this', 'his'). "
        "Do NOT answer the question. If the message is already standalone, return it unchanged.",
    ),
    ("human", "Conversation:\n{history}\n\nLatest message: {query}\n\nStandalone query:"),
])


def format_citation_label(doc: Document) -> str:
    """Format a citation tag using 1-based page numbers for PDFs."""
    source = os.path.basename(str(doc.metadata.get("source", "unknown")))
    page = doc.metadata.get("page")
    return f"{source}, p.{page + 1}" if isinstance(page, int) else source


def format_context_with_citations(docs: list[Document], max_chars: int = config.CONTEXT_MAX_CHARS) -> str:
    """Combine retrieved chunks with source/page headers for inline citing."""
    blocks = []
    total_len = 0
    for doc in docs:
        header = f"[Source: {format_citation_label(doc)}]"
        block = f"{header}\n{doc.page_content.strip()}"
        if total_len + len(block) > max_chars:
            remaining = max_chars - total_len
            if remaining > len(header) + 40:
                blocks.append(block[:remaining] + "...")
            break
        blocks.append(block)
        total_len += len(block) + 2
    return "\n\n".join(blocks)


def _format_history(chat_history: list, window: int = config.CHAT_HISTORY_WINDOW) -> str:
    if not chat_history:
        return ""
    return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-window:])


def route_after_guardrail(state: ChatState) -> str:
    return "__end__" if state.get("guardrail_result") == "blocked" else "contextualize"


def contextualize_node(state: ChatState) -> dict:
    """Rewrite follow-ups into standalone search queries (skipped on turn 1)."""
    t = time.time()
    history = state.get("chat_history") or []
    query = state["query"]

    if not history:
        return {
            "search_query": query,
            "timings": {**state.get("timings", {}), "contextualize": 0.0},
        }

    history_str = _format_history(history, window=6)
    try:
        llm = config.get_llm(model_name=config.ROUTER_LLM_MODEL)
        standalone = (_CONTEXTUALIZE_PROMPT | llm).invoke(
            {"history": history_str, "query": query}
        ).content.strip()
        search_query = standalone or query
        if search_query.lower() != query.lower():
            logger.info("[Contextualize] '%s' → '%s'", query, search_query)
    except Exception as exc:
        logger.warning("[Contextualize] Failed (%s); using original query.", exc)
        search_query = query

    return {
        "search_query": search_query,
        "timings": {**state.get("timings", {}), "contextualize": round(time.time() - t, 2)},
    }


def router_node(state: ChatState) -> dict:
    t = time.time()
    indexed_sources = get_indexed_sources()
    search_query = state.get("search_query") or state["query"]
    route = route_query(search_query, config.get_llm(model_name=config.ROUTER_LLM_MODEL), indexed_sources)
    strategy = route["strategy"]

    source_type = (
        "general_knowledge"
        if strategy == "general_knowledge"
        else "targeted_search"
        if strategy == "targeted_search"
        else "local"
    )
    return {
        "strategy": strategy,
        "target_sources": route.get("sources", []),
        "source_type": source_type,
        "timings": {**state.get("timings", {}), "router": round(time.time() - t, 2)},
    }


def route_after_router(state: ChatState) -> str:
    return "generate_answer" if state.get("strategy") == "general_knowledge" else "retriever"


def retriever_node(state: ChatState) -> dict:
    """Query Pinecone, fetch ±1 neighbor chunks by ID, and rerank on CPU."""
    t = time.time()
    if not is_pinecone_configured():
        logger.warning("[Retriever] PINECONE_API_KEY is not configured.")
        return {
            "retrieved_docs": [],
            "reranker_scores": [],
            "source_type": "local",
            "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
        }

    search_query = state.get("search_query") or state["query"]
    target_sources = state.get("target_sources") or None
    source_type = state.get("source_type", "local")

    raw_docs = query_similar(search_query, top_k=config.TOP_K, target_sources=target_sources)
    expanded_docs = add_neighbor_chunks(raw_docs)

    if not expanded_docs:
        return {
            "retrieved_docs": [],
            "reranker_scores": [],
            "source_type": source_type,
            "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
        }

    if not should_use_reranker(state.get("enable_reranker")):
        return {
            "retrieved_docs": expanded_docs[: config.MAX_RERANKED],
            "reranker_scores": [],
            "source_type": source_type,
            "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
        }

    reranker = get_reranker()
    scores = reranker.score([[search_query, doc.page_content] for doc in expanded_docs])
    top_pairs = sorted(zip(expanded_docs, scores), key=lambda pair: pair[1], reverse=True)[: config.MAX_RERANKED]

    logger.info("[Retriever] Reranked %d → top %d in %.2fs", len(expanded_docs), len(top_pairs), time.time() - t)
    return {
        "retrieved_docs": [doc for doc, _ in top_pairs],
        "reranker_scores": [float(score) for _, score in top_pairs],
        "source_type": source_type,
        "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
    }


def _stream_chain(chain, inputs: dict, token_queue=None) -> str:
    chunks: list[str] = []
    for chunk in chain.stream(inputs):
        text = chunk.content if hasattr(chunk, "content") else str(chunk)
        if text:
            chunks.append(text)
            if token_queue is not None:
                token_queue.put(("token", text))
    return "".join(chunks)


def answer_node(state: ChatState) -> dict:
    """Generate a grounded answer with inline [filename, p.X] citations."""
    t = time.time()
    query = state["query"]
    docs = state.get("retrieved_docs", [])
    source_type = state.get("source_type", "local")
    token_queue = state.get("token_queue")

    history = _format_history(state.get("chat_history") or [])
    history_block = f"Conversation History:\n{history}\n\n" if history else ""

    confidence = state.get("retrieval_confidence")
    too_weak = confidence is not None and confidence < config.RETRIEVAL_REFUSAL_THRESHOLD
    if source_type != "general_knowledge" and (not docs or too_weak):
        msg = (
            "I couldn't find relevant information for that in your uploaded documents. "
            "Try uploading the source file or rephrasing your question."
        )
        if token_queue is not None:
            token_queue.put(("token", msg))
        return {
            "answer": msg,
            "source_type": source_type,
            "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
        }

    llm = config.get_llm()

    if source_type == "general_knowledge":
        today = datetime.now().strftime("%B %d, %Y")
        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                f"You are a helpful personal study assistant. Today's date is {today}. "
                "Answer clearly and concisely. Note: this answer is from general knowledge, "
                "not from the user's uploaded documents.\n\n{history_block}",
            ),
            ("human", "{input}"),
        ])
        answer = _stream_chain(prompt | llm, {"input": query, "history_block": history_block}, token_queue)
        return {
            "answer": answer,
            "source_type": "general_knowledge",
            "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
        }

    context = format_context_with_citations(docs)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a careful, trustworthy personal document and study assistant.\n"
            "Rules:\n"
            "1. Answer ONLY using the document passages provided below.\n"
            "2. Cite facts inline using ONLY bracket tags from Passages below "
            "(never reuse citations from Conversation History), e.g. [resume.pdf, p.1] or [notes.md].\n"
            "3. If the passages do not contain the answer, clearly say: "
            "\"I couldn't find this in your uploaded documents.\" Do NOT guess or use outside facts.\n\n"
            "{history_block}"
            "Passages:\n{context}",
        ),
        ("human", "{input}"),
    ])
    answer = _stream_chain(
        prompt | llm,
        {"input": query, "history_block": history_block, "context": context},
        token_queue,
    )
    return {
        "answer": answer,
        "source_type": source_type,
        "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
    }


@functools.lru_cache(maxsize=1)
def get_compiled_graph():
    """Compile and cache the LangGraph StateGraph once per process."""
    builder = StateGraph(ChatState)

    builder.add_node("guardrail", guardrail_node)
    builder.add_node("contextualize", contextualize_node)
    builder.add_node("router", router_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("evaluate_retrieval", evaluate_retrieval_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("generate_answer", answer_node)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges("guardrail", route_after_guardrail)
    builder.add_edge("contextualize", "router")
    builder.add_conditional_edges("router", route_after_router)
    builder.add_edge("retriever", "evaluate_retrieval")
    builder.add_conditional_edges("evaluate_retrieval", route_after_evaluation)
    builder.add_edge("rewrite_query", "retriever")
    builder.add_edge("generate_answer", END)

    return builder.compile()
