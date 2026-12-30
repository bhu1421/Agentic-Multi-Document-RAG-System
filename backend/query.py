"""
Deterministic filename matching, combined contextualize + route call,
retrieval relevance scoring, and query rewriting.
"""

import math
import re
import time
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from backend import config

logger = config.get_logger(__name__)


# ── Deterministic Source Matching & Combined Router ──────────────────────────

class RouterDecision(BaseModel):
    """Single structured LLM call that resolves follow-ups and chooses strategy."""

    standalone_query: str = Field(
        default="",
        description=(
            "The user's message rewritten into a standalone search query resolving pronouns "
            "(like 'it', 'this', 'his') from Conversation History. Keep unchanged if already standalone."
        ),
    )
    strategy: Literal["general_knowledge", "document_search"] = Field(
        description=(
            "document_search — question is about the uploaded documents or unclear. "
            "general_knowledge — greetings or pure general questions unrelated to uploaded files."
        )
    )
    reasoning: str = Field(default="", description="One-sentence justification.")


def match_sources_in_query(query: str, indexed_sources: list[str]) -> list[str]:
    """Return exact indexed filenames explicitly mentioned in *query* (0 LLM calls)."""
    if not query or not indexed_sources:
        return []
    matched: list[str] = []
    for src in indexed_sources:
        pattern = r"(?<![\w])" + re.escape(src) + r"(?![\w])"
        if re.search(pattern, query, re.IGNORECASE):
            matched.append(src)
    return matched


def _validate_sources(sources: list[str] | None, indexed_sources: list[str]) -> list[str]:
    if not sources:
        return []
    indexed_lower = {s.lower(): s for s in indexed_sources}
    seen: list[str] = []
    for src in sources:
        canonical = indexed_lower.get(src.lower())
        if canonical and canonical not in seen:
            seen.append(canonical)
    return seen


def route_and_contextualize(
    query: str,
    llm,
    indexed_sources: list[str],
    chat_history: list | None = None,
    selected_sources: list[str] | None = None,
) -> dict:
    """Resolve follow-ups and pick retrieval strategy in at most ONE LLM call.

    - 0 LLM calls when the library is empty.
    - 0 LLM calls on turn 1 when the user filters documents or names an exact file.
    - 1 LLM call otherwise (merges contextualize + router).
    """
    if not indexed_sources:
        return {"standalone_query": query, "strategy": "general_knowledge", "sources": []}

    has_history = bool(chat_history)
    explicit_sources = _validate_sources(selected_sources, indexed_sources)
    matched_sources = explicit_sources or match_sources_in_query(query, indexed_sources)

    # Fast path: turn 1 already scoped to specific file(s) — skip the router LLM call entirely.
    if not has_history and matched_sources:
        logger.info("[Router] Direct match (0 LLM calls) -> targeted_search | sources=%s", matched_sources)
        return {"standalone_query": query, "strategy": "targeted_search", "sources": matched_sources}

    sources_list = "\n".join(f"- {src}" for src in indexed_sources)
    history_block = ""
    if has_history:
        history_str = "\n".join(
            f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-6:]
        )
        history_block = f"Conversation History:\n{history_str}\n\n"

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the query processor for a personal document and study assistant.\n\n"
            "Uploaded documents:\n"
            f"{sources_list}\n\n"
            "Do TWO things in one step:\n"
            "1. standalone_query — if Conversation History is present, rewrite the latest message "
            "into a standalone search query (resolve pronouns like 'it', 'this', 'his'). "
            "If already standalone or there is no history, return it unchanged.\n"
            "2. strategy:\n"
            "   - document_search: questions about the uploaded documents.\n"
            "   - general_knowledge: greetings or pure general questions unrelated to uploaded files.\n"
            "When unsure between document_search and general_knowledge, prefer document_search.",
        ),
        ("human", "{history_block}Latest message: {query}"),
    ])

    t = time.time()
    try:
        raw = (prompt | llm.with_structured_output(RouterDecision)).invoke(
            {"history_block": history_block, "query": query}
        )
        decision = RouterDecision(**raw) if isinstance(raw, dict) else raw
    except Exception as exc:
        logger.warning("[Router] Structured output failed (%s); falling back safely.", exc)
        if matched_sources:
            return {"standalone_query": query, "strategy": "targeted_search", "sources": matched_sources}
        return {"standalone_query": query, "strategy": "document_search", "sources": []}

    standalone = (decision.standalone_query or "").strip() or query
    if has_history and standalone.lower() != query.lower():
        logger.info("[Router] Contextualized '%s' → '%s'", query, standalone)

    # Re-check filenames on the resolved query (catches follow-ups referring to a specific PDF).
    final_sources = explicit_sources or matched_sources or match_sources_in_query(standalone, indexed_sources)
    if final_sources:
        logger.info("[Router] '%s' -> targeted_search | sources=%s | %.2fs", standalone, final_sources, time.time() - t)
        return {"standalone_query": standalone, "strategy": "targeted_search", "sources": final_sources}

    logger.info("[Router] '%s' -> %s | %.2fs", standalone, decision.strategy, time.time() - t)
    return {"standalone_query": standalone, "strategy": decision.strategy, "sources": []}


def route_query(query: str, llm, indexed_sources: list[str]) -> dict:
    """Single-turn convenience wrapper used by eval/benchmark.py."""
    return route_and_contextualize(query, llm, indexed_sources)


# ── Retrieval Evaluation & Query Rewriting ────────────────────────────────────

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the search query so a semantic vector database retrieves more relevant document passages.\n"
        "Preserve intent, clarify ambiguous terms, and return ONLY the rewritten query with no quotes.",
    ),
    ("human", "Original search query: {query}\n\nRewritten query:"),
])


def evaluate_retrieval_node(state: dict) -> dict:
    """Compute calibrated confidence from cross-encoder logits (None if reranker off)."""
    t = time.time()
    docs = state.get("retrieved_docs", [])
    reranker_scores = state.get("reranker_scores") or []

    if not docs:
        return {
            "retrieval_confidence": 0.0,
            "timings": {**state.get("timings", {}), "evaluate_retrieval": round(time.time() - t, 4)},
        }

    if reranker_scores:
        top_scores = reranker_scores[:5]
        normalised = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(s))))) for s in top_scores]
        avg_score = round(sum(normalised) / len(normalised), 4)
        logger.info("[EvalRetrieval] Cross-encoder confidence=%.3f", avg_score)
        return {
            "retrieval_confidence": avg_score,
            "timings": {**state.get("timings", {}), "evaluate_retrieval": round(time.time() - t, 4)},
        }

    return {
        "retrieval_confidence": None,
        "timings": {**state.get("timings", {}), "evaluate_retrieval": round(time.time() - t, 4)},
    }


def rewrite_query_node(state: dict) -> dict:
    """Rewrite ``search_query`` without overwriting the user's original question."""
    t = time.time()
    current_search = state.get("search_query") or state.get("query", "")
    attempts = state.get("retrieval_attempts", 0)

    try:
        llm = config.get_llm(model_name=config.ROUTER_LLM_MODEL)
        rewritten = (_REWRITE_PROMPT | llm).invoke({"query": current_search}).content.strip()
        if not rewritten:
            rewritten = current_search
        elif rewritten.lower() != current_search.lower():
            logger.info("[Rewrite] '%s' → '%s' (attempt %d)", current_search, rewritten, attempts + 1)
    except Exception as exc:
        logger.warning("[Rewrite] Failed (%s); keeping query unchanged", exc)
        rewritten = current_search

    return {
        "search_query": rewritten,
        "rewritten_query": rewritten,
        "retrieval_attempts": attempts + 1,
        "retrieved_docs": [],
        "reranker_scores": [],
        "timings": {**state.get("timings", {}), "rewrite_query": round(time.time() - t, 2)},
    }


def route_after_evaluation(state: dict) -> str:
    """Retry once with a rewritten query if confidence is below threshold."""
    if state.get("retrieval_attempts", 0) >= config.MAX_RETRIEVAL_ATTEMPTS:
        return "generate_answer"

    confidence = state.get("retrieval_confidence")
    if confidence is None:
        return "generate_answer"

    return "rewrite_query" if confidence < config.RETRIEVAL_CONFIDENCE_THRESHOLD else "generate_answer"
