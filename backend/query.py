"""
Query routing, retrieval relevance scoring, and query rewriting.
"""

import math
import time
from typing import List, Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from backend import config

logger = config.get_logger(__name__)


# ── Query Router ──────────────────────────────────────────────────────────────

class RouterDecision(BaseModel):
    """Structured routing decision produced by the LLM."""

    strategy: Literal["general_knowledge", "targeted_search", "document_search"] = Field(
        description=(
            "targeted_search — query mentions a specific uploaded document. "
            "document_search — query spans uploaded documents or has no single named file. "
            "general_knowledge — greetings or general concepts unrelated to uploaded files."
        )
    )
    sources: List[str] = Field(
        default_factory=list,
        description="For targeted_search only: exact filenames from the uploaded documents list.",
    )
    reasoning: str = Field(default="", description="One-sentence justification.")


def route_query(query: str, llm, indexed_sources: list[str]) -> dict:
    """Classify *query* into targeted_search, document_search, or general_knowledge."""
    if not indexed_sources:
        return {"strategy": "general_knowledge", "sources": []}

    sources_list = "\n".join(f"- {src}" for src in indexed_sources)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a query router for a personal document and study assistant.\n\n"
            "Uploaded documents:\n"
            f"{sources_list}\n\n"
            "Strategies:\n"
            "1. targeted_search — the user mentions a specific uploaded filename (exact or clear match, "
            "e.g. 'resume.pdf', 'notes.md', or 'my study guide'). Include exact filename(s) in 'sources'.\n"
            "2. document_search — questions spanning all uploaded documents, or without naming one specific file.\n"
            "3. general_knowledge — greetings or pure general questions unrelated to the uploaded files.\n\n"
            "RULES:\n"
            "- If an exact filename from the list above appears in the query, ALWAYS choose targeted_search.\n"
            "- When unsure between document_search and general_knowledge, prefer document_search.",
        ),
        ("human", "{query}"),
    ])

    t = time.time()
    try:
        raw = (prompt | llm.with_structured_output(RouterDecision)).invoke({"query": query})
        decision = RouterDecision(**raw) if isinstance(raw, dict) else raw
    except Exception as exc:
        logger.warning("[Router] Structured output failed (%s); defaulting to document_search.", exc)
        return {"strategy": "document_search", "sources": []}

    logger.info("[Router] '%s' -> %s | sources=%s | %.2fs", query, decision.strategy, decision.sources, time.time() - t)

    if decision.strategy == "targeted_search":
        indexed_lower = {s.lower(): s for s in indexed_sources}
        valid = [indexed_lower[s.lower()] for s in decision.sources if s.lower() in indexed_lower]
        if valid:
            return {"strategy": "targeted_search", "sources": valid}
        logger.warning("[Router] Unknown sources %s; falling back to document_search.", decision.sources)
        return {"strategy": "document_search", "sources": []}

    return {"strategy": decision.strategy, "sources": decision.sources}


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
