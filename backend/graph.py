"""
LangGraph workflow nodes and graph compilation.
"""

import functools
import time
from datetime import datetime

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from backend import config
from backend.cache import cache_check_node, cache_store_node, route_after_cache
from backend.guardrail import guardrail_node
from backend.llm import get_llm
from backend.logger import get_logger
from backend.retrieval import (
    build_retrieval_pipeline,
    expand_to_parent_context,
    get_reranker,
    hybrid_retrieve,
    should_use_reranker,
)
from backend.rewrite import (
    evaluate_retrieval_node,
    rewrite_query_node,
    route_after_evaluation,
)
from backend.router import route_query
from backend.state import AgentState
from backend.vectordb import get_indexed_sources, get_vector_store

logger = get_logger(__name__)

_INSUFFICIENT_MARKER = "INSUFFICIENT_CONTEXT"


def route_after_guardrail(state: AgentState) -> str:
    return "__end__" if state.get("guardrail_result") == "blocked" else "router"


def router_node(state: AgentState) -> dict:
    """Classify the query into llm_knowledge | web_search | targeted_search | all_docs."""
    t = time.time()
    indexed_sources = get_indexed_sources(state.get("user_id"))
    route = route_query(state["query"], get_llm(model_name=config.ROUTER_LLM_MODEL), indexed_sources)
    strategy = route["strategy"]

    return {
        "strategy": strategy,
        "target_sources": route.get("sources", []),
        "source_type": strategy if strategy in {"llm_knowledge", "targeted_search", "web_search"} else "local",
        "timings": {**state.get("timings", {}), "router": round(time.time() - t, 2)},
    }


def route_after_router(state: AgentState) -> str:
    strategy = state.get("strategy")
    if strategy == "llm_knowledge":
        return "generate_answer"
    if strategy == "web_search":
        return "web_search"
    return "retriever"


def retriever_node(state: AgentState) -> dict:
    """Run hybrid/dense retrieval, parent expansion, and optional cross-encoder reranking."""
    t = time.time()
    store = get_vector_store()
    if not store:
        return {
            "retrieved_docs": [],
            "reranker_scores": [],
            "source_type": "llm_knowledge",
            "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
        }

    search_query = state.get("search_query") or state["query"]
    target_sources = state.get("target_sources") or None
    source_type = state.get("source_type", "local")
    user_id = state.get("user_id")

    if config.ENABLE_HYBRID_SEARCH:
        raw_docs = hybrid_retrieve(search_query, store, target_sources, user_id)
    else:
        metadata_filters = {"user_id": user_id} if user_id else None
        raw_docs = build_retrieval_pipeline(store, target_sources, metadata_filters).invoke(search_query)

    expanded_docs = expand_to_parent_context(raw_docs, store, user_id=user_id)
    if not expanded_docs:
        return {
            "retrieved_docs": [],
            "reranker_scores": [],
            "source_type": source_type,
            "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
        }

    if not should_use_reranker(state.get("enable_reranker")):
        top_docs = expanded_docs[: config.MAX_RERANKED]
        logger.info("[Retriever] Reranker off; kept top %d docs", len(top_docs))
        return {
            "retrieved_docs": top_docs,
            "reranker_scores": [],
            "source_type": source_type,
            "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
        }

    reranker = get_reranker()
    scores = reranker.score([[search_query, doc.page_content] for doc in expanded_docs])
    scored = sorted(zip(expanded_docs, scores), key=lambda pair: pair[1], reverse=True)
    top_pairs = scored[: config.MAX_RERANKED]
    top_docs = [doc for doc, _ in top_pairs]
    top_scores = [float(score) for _, score in top_pairs]

    logger.info("[Retriever] Reranked %d → top %d in %.2fs", len(expanded_docs), len(top_docs), time.time() - t)
    return {
        "retrieved_docs": top_docs,
        "reranker_scores": top_scores,
        "source_type": source_type,
        "timings": {**state.get("timings", {}), "retriever": round(time.time() - t, 2)},
    }


def web_search_node(state: AgentState) -> dict:
    """Fetch external/live search results via Tavily."""
    from langchain_community.tools.tavily_search import TavilySearchResults

    t = time.time()
    source_type = "hybrid_web" if state.get("source_type") != "web_search" else "web"

    try:
        results = TavilySearchResults(max_results=3).invoke({"query": state["query"]})
        doc = Document(
            page_content=f"Web Search Results:\n{results}",
            metadata={"source": "tavily_web_search", "origin": "web", "file_type": "web"},
        )
        return {
            "retrieved_docs": [doc],
            "source_type": source_type,
            "web_search_attempted": True,
            "timings": {**state.get("timings", {}), "web_search": round(time.time() - t, 2)},
        }
    except Exception as exc:
        logger.warning("[WebSearch] Search failed: %s", exc)
        return {
            "retrieved_docs": [],
            "source_type": source_type,
            "web_search_attempted": True,
            "timings": {**state.get("timings", {}), "web_search": round(time.time() - t, 2)},
        }


def _stream_chain(chain, inputs: dict, token_queue=None, check_insufficient: bool = False) -> str:
    """Stream *chain* live into *token_queue* as ``("token", text)`` events.

    When ``check_insufficient`` is True, holds back only the opening characters
    if they match a prefix of ``INSUFFICIENT_CONTEXT`` so the marker never
    flashes in the UI before triggering web fallback.
    """
    chunks: list[str] = []
    prefix_buffer = ""
    streaming_open = not check_insufficient

    for chunk in chain.stream(inputs):
        text = chunk.content if hasattr(chunk, "content") else str(chunk)
        if not text:
            continue
        chunks.append(text)

        if token_queue is None:
            continue
        if streaming_open:
            token_queue.put(("token", text))
            continue

        prefix_buffer += text
        stripped = prefix_buffer.lstrip()
        if not stripped or _INSUFFICIENT_MARKER.startswith(stripped):
            continue
        if stripped.startswith(_INSUFFICIENT_MARKER):
            return "".join(chunks)

        token_queue.put(("token", prefix_buffer))
        prefix_buffer = ""
        streaming_open = True

    if token_queue is not None and not streaming_open and prefix_buffer:
        if not prefix_buffer.lstrip().startswith(_INSUFFICIENT_MARKER):
            token_queue.put(("token", prefix_buffer))

    return "".join(chunks)


def answer_node(state: AgentState) -> dict:
    """Generate the final answer from retrieved evidence or model knowledge."""
    t = time.time()
    llm = get_llm()
    query = state["query"]
    chat_history = state.get("chat_history", [])
    docs = state.get("retrieved_docs", [])
    token_queue = state.get("token_queue")

    history_str = (
        "Chat History:\n"
        + "\n".join(
            f"{m['role'].capitalize()}: {m['content']}"
            for m in chat_history[-config.CHAT_HISTORY_WINDOW :]
        )
        + "\n\n"
    ) if chat_history else ""

    if not docs:
        if state.get("web_search_attempted"):
            msg = (
                "I couldn't retrieve live web search results right now, so I can't verify "
                "a current answer. Please try again in a moment."
            )
            if token_queue is not None:
                token_queue.put(("token", msg))
            return {
                "answer": msg,
                "needs_web_search": False,
                "source_type": "web",
                "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
            }

        current_date = datetime.now().strftime("%B %d, %Y")
        prompt = ChatPromptTemplate.from_messages([
            ("system", f"You are a friendly AI assistant. Today's date is {current_date}. Be helpful and concise.\n\n{{history_str}}"),
            ("human", "{input}"),
        ])
        answer = _stream_chain(prompt | llm, {"input": query, "history_str": history_str}, token_queue)
        return {
            "answer": answer,
            "needs_web_search": False,
            "source_type": "llm_knowledge",
            "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
        }

    context = "\n\n".join(doc.page_content for doc in docs)
    if len(context) > config.CONTEXT_MAX_CHARS:
        context = context[: config.CONTEXT_MAX_CHARS] + "\n...[Context truncated due to length]..."

    is_web = state.get("source_type") in {"web", "hybrid_web"}
    if is_web:
        system_prompt = (
            "You are an expert assistant. Use the web search results below to answer "
            "the user's current or time-sensitive question clearly.\n\n"
            "{history_str}Web context:\n{context}"
        )
    else:
        system_prompt = (
            "You are an expert assistant. Use the document context below as your primary source.\n\n"
            f"CRITICAL: If the context does not contain the answer, output exactly: '{_INSUFFICIENT_MARKER}'\n\n"
            "{history_str}Context:\n{context}"
        )

    prompt = ChatPromptTemplate.from_messages([("system", system_prompt), ("human", "{input}")])
    answer = _stream_chain(
        prompt | llm,
        {"input": query, "history_str": history_str, "context": context},
        token_queue=token_queue,
        check_insufficient=not is_web,
    )

    if not is_web and answer.strip().startswith(_INSUFFICIENT_MARKER):
        logger.info("[Answer] Insufficient context; triggering web search fallback.")
        return {
            "needs_web_search": True,
            "answer": "",
            "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
        }

    return {
        "answer": answer,
        "needs_web_search": False,
        "timings": {**state.get("timings", {}), "generate_answer": round(time.time() - t, 2)},
    }


def route_after_answer(state: AgentState) -> str:
    if state.get("needs_web_search") and not state.get("web_search_attempted", False):
        return "web_search"
    return "cache_store"


@functools.lru_cache(maxsize=1)
def get_compiled_graph():
    """Build and cache the compiled LangGraph StateGraph (compiled once per process)."""
    builder = StateGraph(AgentState)

    builder.add_node("cache_check", cache_check_node)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("router", router_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("evaluate_retrieval", evaluate_retrieval_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("generate_answer", answer_node)
    builder.add_node("cache_store", cache_store_node)

    builder.add_edge(START, "cache_check")
    builder.add_conditional_edges("cache_check", route_after_cache)
    builder.add_conditional_edges("guardrail", route_after_guardrail)
    builder.add_conditional_edges("router", route_after_router)
    builder.add_edge("retriever", "evaluate_retrieval")
    builder.add_conditional_edges("evaluate_retrieval", route_after_evaluation)
    builder.add_edge("rewrite_query", "retriever")
    builder.add_edge("web_search", "generate_answer")
    builder.add_conditional_edges("generate_answer", route_after_answer)
    builder.add_edge("cache_store", END)

    return builder.compile()
