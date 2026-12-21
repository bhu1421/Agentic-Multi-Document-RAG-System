"""
Retrieval evaluation and query rewriting nodes.

Reuses cross-encoder scores produced by ``retriever_node`` and writes any
rewritten query into ``search_query`` so ``query`` stays untouched.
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
        llm = get_llm(model_name=config.ROUTER_LLM_MODEL)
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
