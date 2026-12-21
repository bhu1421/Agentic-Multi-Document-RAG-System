"""
Query router using Pydantic structured output.
"""

import time
from typing import List, Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from backend.logger import get_logger

logger = get_logger(__name__)


class RouterDecision(BaseModel):
    """Structured routing decision produced by the LLM."""

    strategy: Literal["llm_knowledge", "web_search", "targeted_search", "all_docs"] = Field(
        description=(
            "llm_knowledge — greetings or general knowledge unrelated to uploaded docs. "
            "web_search — live/current/today/price/weather/news questions. "
            "targeted_search — query clearly about a specific named document. "
            "all_docs — broad questions about uploaded documents or when unsure."
        )
    )
    sources: List[str] = Field(
        default_factory=list,
        description="For targeted_search only: exact filenames from the available sources list.",
    )
    reasoning: str = Field(
        default="",
        description="One-sentence justification for logging.",
    )


def route_query(query: str, llm, indexed_sources: list[str]) -> dict:
    """Classify *query* into a retrieval strategy using structured LLM output."""
    sources_list = (
        "\n".join(f"- {src}" for src in indexed_sources)
        if indexed_sources
        else "- (no documents indexed)"
    )

    router_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a query router for a RAG system.\n\n"
            "Available indexed documents:\n"
            f"{sources_list}\n\n"
            "Routing strategies:\n"
            "1. llm_knowledge — greetings, casual chat, or general knowledge unrelated to documents.\n"
            "2. web_search — current/live/today/latest/price/rate/weather/news questions.\n"
            "3. targeted_search — query clearly references a specific named document above. "
            "Put exact filename(s) in 'sources'.\n"
            "4. all_docs — questions about 'my documents', 'the uploaded file', 'my resume', "
            "or research spanning all documents.\n\n"
            "RULES:\n"
            "- If the user asks to analyze/read/summarize their uploaded file or resume, "
            "choose all_docs or targeted_search.\n"
            "- If the query asks for live/current/today/price/rate/news info, choose web_search.\n"
            "- For general conceptual questions (e.g. 'how to analyze a resume'), choose llm_knowledge.",
        ),
        ("human", "{query}"),
    ])

    chain = router_prompt | llm.with_structured_output(RouterDecision)
    t = time.time()

    try:
        raw = chain.invoke({"query": query})
        decision = RouterDecision(**raw) if isinstance(raw, dict) else raw
    except Exception as exc:
        logger.warning("[Router] Structured output failed (%s); defaulting to all_docs.", exc)
        return {"strategy": "all_docs", "sources": []}

    logger.info(
        "[Router] '%s' -> %s | sources=%s | %.2fs",
        query,
        decision.strategy,
        decision.sources,
        time.time() - t,
    )

    if decision.strategy == "targeted_search":
        indexed_lower = {s.lower(): s for s in indexed_sources}
        valid_sources = [indexed_lower[s.lower()] for s in decision.sources if s.lower() in indexed_lower]
        if valid_sources:
            return {"strategy": "targeted_search", "sources": valid_sources}
        logger.warning("[Router] Sources %s not found; falling back to all_docs.", decision.sources)
        return {"strategy": "all_docs", "sources": []}

    return {"strategy": decision.strategy, "sources": decision.sources}
