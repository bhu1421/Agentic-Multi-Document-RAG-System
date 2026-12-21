"""
Lightweight LangSmith tracing metadata and user-feedback helpers.
"""

import functools
import os
import uuid

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)


def is_tracing_enabled() -> bool:
    """Return True when LangSmith tracing and an API key are both configured."""
    return (
        os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
        and bool(os.getenv("LANGCHAIN_API_KEY"))
    )


def build_run_config(
    run_id: uuid.UUID,
    session_id: str,
    mode: str,
    enable_reranker: bool | None = None,
) -> dict:
    """Build a LangGraph RunnableConfig with LangSmith tags and metadata."""
    return {
        "run_id": run_id,
        "run_name": "study_assistant",
        "tags": ["study-rag", mode],
        "metadata": {
            "session_id": session_id,
            "llm_model": config.LLM_MODEL,
            "router_model": config.ROUTER_LLM_MODEL,
            "reranker_model": config.RERANKER_MODEL,
            "enable_reranker": config.DEFAULT_ENABLE_RERANKER if enable_reranker is None else enable_reranker,
        },
    }


@functools.lru_cache(maxsize=1)
def get_langsmith_client():
    """Return a cached LangSmith Client, or None if tracing is unavailable."""
    if not is_tracing_enabled():
        return None
    try:
        from langsmith import Client

        return Client()
    except Exception as exc:
        logger.warning("[LangSmith] Failed to initialise client: %s", exc)
        return None


def submit_feedback(
    run_id: str,
    score: float,
    key: str = "user_rating",
    comment: str | None = None,
) -> bool:
    """Attach user feedback (1.0 thumbs-up / 0.0 thumbs-down) to a LangSmith run."""
    if not run_id:
        return False

    client = get_langsmith_client()
    if client is None:
        return False

    try:
        client.create_feedback(run_id=run_id, key=key, score=score, comment=comment)
        logger.info("[LangSmith] Feedback recorded: run_id=%s %s=%s", run_id, key, score)
        return True
    except Exception as exc:
        logger.warning("[LangSmith] Feedback submission failed: %s", exc)
        return False
