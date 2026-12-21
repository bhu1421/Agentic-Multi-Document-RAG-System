from typing import Any, List, Optional, TypedDict
from langchain_core.documents import Document


class ChatState(TypedDict):
    """Shared state passed between steps of the question-answering flow."""

    # ── Input & per-request options ───────────────────────────────────────────
    query: str                       # Original user question (never overwritten)
    search_query: str                # Standalone/rewritten query used for retrieval
    chat_history: list
    enable_reranker: Optional[bool]  # None = config.DEFAULT_ENABLE_RERANKER

    # ── Guardrail ─────────────────────────────────────────────────────────────
    guardrail_result: str            # "pass" | "blocked"
    guardrail_reason: str

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieved_docs: List[Document]
    reranker_scores: List[float]
    target_sources: List[str]

    # ── Query Rewriting ───────────────────────────────────────────────────────
    rewritten_query: str
    retrieval_attempts: int
    retrieval_confidence: Optional[float]  # None when reranker is disabled

    # ── Routing / Control ─────────────────────────────────────────────────────
    strategy: str                    # "document_search" | "targeted_search" | "general_knowledge"
    source_type: str                 # "local" | "targeted_search" | "general_knowledge" | "guardrail"

    # ── Output & Observability ────────────────────────────────────────────────
    answer: str
    timings: dict
    token_queue: Any                 # Optional queue.Queue for live token streaming
