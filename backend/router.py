"""
Query router for the Personal Document & Study Assistant.

Routes to one of three strategies:
- ``document_search``   — search across all uploaded documents (default)
- ``targeted_search``   — restrict search to specific named document(s)
- ``general_knowledge`` — greetings or standalone concepts unrelated to uploaded docs
"""

import time
from typing import List, Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from backend.logger import get_logger

logger = get_logger(__name__)


class RouterDecision(BaseModel):
    """Structured routing decision produced by the LLM."""

    strategy: Literal["general_knowledge", "targeted_search", "document_search"] = Field(
        description=(
            "targeted_search — query clearly asks about a specific named uploaded document. "
            "document_search — query is about the user's documents/notes/resume or could be answered by them. "
            "general_knowledge — greetings or general conceptual questions with no reference to uploaded docs."
        )
    )
    sources: List[str] = Field(
        default_factory=list,
        description="For targeted_search only: exact filenames from the available sources list.",
    )
    reasoning: str = Field(default="", description="One-sentence justification.")


def route_query(query: str, llm, indexed_sources: list[str]) -> dict:
    """Classify *query* into a document-assistant routing strategy."""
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

    logger.info(
        "[Router] '%s' -> %s | sources=%s | %.2fs",
        query,
        decision.strategy,
        decision.sources,
        time.time() - t,
    )

    if decision.strategy == "targeted_search":
        indexed_lower = {s.lower(): s for s in indexed_sources}
        valid = [indexed_lower[s.lower()] for s in decision.sources if s.lower() in indexed_lower]
        if valid:
            return {"strategy": "targeted_search", "sources": valid}
        logger.warning("[Router] Unknown sources %s; falling back to document_search.", decision.sources)
        return {"strategy": "document_search", "sources": []}

    return {"strategy": decision.strategy, "sources": decision.sources}
