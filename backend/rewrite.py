"""
Retrieval evaluation and query rewriting nodes.

Reuses cross-encoder scores produced by ``retriever_node`` (no double scoring)
and writes rewritten queries into ``search_query`` so the user's original
``query`` is always preserved for answer generation.
"""

import math
import time

from langchain_core.prompts import ChatPromptTemplate

from backend import config
from backend.llm import get_llm
from backend.logger import get_logger

logger = get_logger(__name__)

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a search query optimiser for a document retrieval system. "
        "Rewrite the query to retrieve more relevant document chunks.\n"
        "Rules: preserve intent, make terms specific, expand abbreviations, "
        "and return ONLY the rewritten query with no quotes or explanation.",
    ),
    ("human", "Original query: {query}\n\nRewritten query:"),
])


def evaluate_retrieval_node(state: dict) -> dict:
    """Score retrieval quality using existing cross-encoder scores when available.

    When reranking is disabled, ``retrieval_confidence`` is ``None`` so the UI
    never displays a fake percentage computed from chunk count.
    """
    t = time.time()
    docs = state.get("retrieved_docs", [])
    reranker_scores = state.get("reranker_scores") or []

    if not docs:
        logger.info("[EvalRetrieval] No docs retrieved → confidence=0.0")
        return {
            "retrieval_confidence": 0.0,
            "timings": {**state.get("timings", {}), "evaluate_retrieval": round(time.time() - t, 2)},
        }

    if reranker_scores:
        top_scores = reranker_scores[:5]
        normalised = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(s))))) for s in top_scores]
        avg_score = round(sum(normalised) / len(normalised), 4)
        logger.info("[EvalRetrieval] Reused reranker scores → confidence=%.3f", avg_score)
        return {
            "retrieval_confidence": avg_score,
            "timings": {**state.get("timings", {}), "evaluate_retrieval": round(time.time() - t, 2)},
        }

    # Reranker disabled: docs exist, but no calibrated relevance score is available.
    logger.info("[EvalRetrieval] Reranker off; %d doc(s) retrieved (unscored)", len(docs))
    return {
        "retrieval_confidence": None,
        "timings": {**state.get("timings", {}), "evaluate_retrieval": round(time.time() - t, 2)},
    }


def rewrite_query_node(state: dict) -> dict:
    """Rewrite the retrieval query without overwriting the user's original question."""
    t = time.time()
    current_search = state.get("search_query") or state.get("query", "")
    attempts = state.get("retrieval_attempts", 0)
    llm = get_llm()

    try:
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
    """Retry with a rewritten query if docs are empty or reranker confidence is low."""
    attempts = state.get("retrieval_attempts", 0)
    if attempts >= config.MAX_RETRIEVAL_ATTEMPTS:
        return "generate_answer"

    confidence = state.get("retrieval_confidence")
    if confidence is None:
        return "generate_answer"

    if confidence < config.RETRIEVAL_CONFIDENCE_THRESHOLD:
        return "rewrite_query"
    return "generate_answer"
