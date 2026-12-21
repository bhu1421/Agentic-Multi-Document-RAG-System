from typing import Any, List, Optional, TypedDict
from langchain_core.documents import Document


class AgentState(TypedDict):
    """Shared state passed between LangGraph nodes.

    Initialize every key before invoking the graph (see rag._build_initial_state).
    """

    # ── Input & per-request options ───────────────────────────────────────────
    query: str                       # Original user question (never overwritten)
    search_query: str                # Active retrieval query (may be rewritten)
    chat_history: list
    user_id: str
    enable_reranker: Optional[bool]  # None = auto-detect (env / GPU)

    # ── Guardrail ─────────────────────────────────────────────────────────────
    guardrail_result: str            # "pass" | "blocked"
    guardrail_reason: str

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieved_docs: List[Document]
    reranker_scores: List[float]     # Raw cross-encoder scores aligned with retrieved_docs
    target_sources: List[str]

    # ── Query Rewriting ───────────────────────────────────────────────────────
    rewritten_query: str
    retrieval_attempts: int
    retrieval_confidence: Optional[float]  # None when not scored by cross-encoder

    # ── Routing / Control ─────────────────────────────────────────────────────
    strategy: str
    source_type: str
    needs_web_search: bool
    web_search_attempted: bool

    # ── Cache ─────────────────────────────────────────────────────────────────
    cache_hit: bool

    # ── Output ────────────────────────────────────────────────────────────────
    answer: str

    # ── Observability ─────────────────────────────────────────────────────────
    timings: dict

    # ── Streaming ─────────────────────────────────────────────────────────────
    # Optional queue.Queue receiving ("token", text) tuples during generation.
    token_queue: Any
