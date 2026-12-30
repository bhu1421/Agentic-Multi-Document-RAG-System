"""
Pipeline entry points (streaming + sync) and optional LangSmith helpers.
"""

import functools
import os
import queue
import threading
import time
import uuid
from typing import Generator

from backend import config
from backend.graph import get_compiled_graph

logger = config.get_logger(__name__)

NODE_LABELS: dict[str, str] = {
    "router": "🔀 Understanding query...",
    "retriever": "📂 Searching & reranking documents...",
    "evaluate_retrieval": "📊 Scoring relevance...",
    "rewrite_query": "✏️ Refining search query...",
    "generate_answer": "✍️ Writing cited answer...",
}


def validate_query(query: str) -> str | None:
    """Return a user-friendly error message for empty or oversized queries."""
    if not query or not query.strip():
        return "Please type a question about your documents and try again."
    if len(query) > config.MAX_QUERY_LENGTH:
        return f"Query is too long ({len(query):,} chars, max {config.MAX_QUERY_LENGTH:,}). Please shorten it."
    return None


# ── Optional LangSmith Tracing & Feedback ─────────────────────────────────────

def is_tracing_enabled() -> bool:
    """Return True when LangSmith tracing and an API key are configured."""
    flag = (
        os.getenv("LANGSMITH_TRACING")
        or os.getenv("LANGSMITH_TRACING_V2")
        or os.getenv("LANGCHAIN_TRACING_V2")
        or ""
    ).lower()
    api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
    return flag == "true" and bool(api_key)


def build_run_config(
    run_id: uuid.UUID,
    mode: str,
    enable_reranker: bool | None = None,
) -> dict:
    return {
        "run_id": run_id,
        "run_name": "study_assistant",
        "tags": ["study-rag", mode],
        "metadata": {
            "llm_model": config.LLM_MODEL,
            "router_model": config.ROUTER_LLM_MODEL,
            "reranker_model": config.RERANKER_MODEL,
            "enable_reranker": config.DEFAULT_ENABLE_RERANKER if enable_reranker is None else enable_reranker,
        },
    }


@functools.lru_cache(maxsize=1)
def get_langsmith_client():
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


# ── Pipeline Entry Points ─────────────────────────────────────────────────────

def _build_initial_state(
    query: str,
    chat_history: list | None,
    enable_reranker: bool | None = None,
    enable_web_search: bool = config.DEFAULT_ENABLE_WEB_SEARCH,
    selected_sources: list[str] | None = None,
    study_mode: str | None = None,
    token_queue=None,
) -> dict:
    return {
        "query": query,
        "search_query": query,
        "chat_history": chat_history or [],
        "enable_reranker": enable_reranker,
        "enable_web_search": bool(enable_web_search),
        "selected_sources": selected_sources or [],
        "study_mode": study_mode or config.DEFAULT_STUDY_MODE,
        "retrieved_docs": [],
        "reranker_scores": [],
        "target_sources": [],
        "rewritten_query": "",
        "retrieval_attempts": 0,
        "retrieval_confidence": None,
        "strategy": "",
        "source_type": "",
        "answer": "",
        "timings": {},
        "token_queue": token_queue,
    }


def stream_answer(
    query: str,
    chat_history: list | None = None,
    enable_reranker: bool | None = None,
    enable_web_search: bool = config.DEFAULT_ENABLE_WEB_SEARCH,
    selected_sources: list[str] | None = None,
    study_mode: str | None = None,
) -> Generator[tuple[str, object], None, None]:
    """Run the graph in a background thread and yield node/token events live."""
    validation_error = validate_query(query)
    if validation_error:
        yield ("error", validation_error)
        return

    total_start = time.time()
    run_id = uuid.uuid4()
    run_config = build_run_config(run_id=run_id, mode="stream", enable_reranker=enable_reranker)
    event_q: queue.Queue = queue.Queue()
    initial_state = _build_initial_state(
        query,
        chat_history,
        enable_reranker,
        enable_web_search=enable_web_search,
        selected_sources=selected_sources,
        study_mode=study_mode,
        token_queue=event_q,
    )
    final_state = initial_state.copy()
    graph = get_compiled_graph()

    def _run_graph() -> None:
        try:
            for chunk in graph.stream(initial_state, config=run_config, stream_mode="updates"):
                node_name = next(iter(chunk))
                event_q.put(("__node__", (node_name, chunk[node_name])))
        except Exception as exc:
            event_q.put(("__error__", exc))
        finally:
            event_q.put(("__done__", None))

    worker = threading.Thread(target=_run_graph, daemon=True)
    worker.start()

    try:
        while True:
            kind, payload = event_q.get()
            if kind == "token":
                yield ("token", payload)
            elif kind == "__node__":
                node_name, updates = payload
                final_state.update(updates)
                yield ("node", node_name)
            elif kind == "__error__":
                logger.error("[Stream] Pipeline failed", exc_info=payload)
                yield ("error", "The pipeline encountered an error. Please try again.")
                return
            elif kind == "__done__":
                break
    finally:
        worker.join(timeout=1.0)

    elapsed = time.time() - total_start
    answer = final_state.get("answer") or "I couldn't generate an answer."
    source_type = final_state.get("source_type", "local")
    docs = final_state.get("retrieved_docs") or []
    timings = final_state.get("timings", {})
    confidence = final_state.get("retrieval_confidence")

    logger.info("[Stream] %.1fs source=%s docs=%d timings=%s", elapsed, source_type, len(docs), timings)

    yield ("answer", answer)
    yield (
        "meta",
        {
            "run_id": str(run_id),
            "source_type": source_type,
            "docs": docs,
            "elapsed": elapsed,
            "timings": timings,
            "retrieval_confidence": confidence,
        },
    )


def get_answer(
    query: str,
    chat_history: list | None = None,
    enable_reranker: bool | None = None,
    enable_web_search: bool = config.DEFAULT_ENABLE_WEB_SEARCH,
    selected_sources: list[str] | None = None,
    study_mode: str | None = None,
) -> dict | None:
    """Synchronous non-streaming entry point."""
    validation_error = validate_query(query)
    if validation_error:
        return {
            "run_id": None,
            "answer": validation_error,
            "context": [],
            "source_type": "validation",
            "timings": {},
            "retrieval_confidence": None,
        }

    total_start = time.time()
    run_id = uuid.uuid4()
    run_config = build_run_config(run_id=run_id, mode="sync", enable_reranker=enable_reranker)
    initial_state = _build_initial_state(
        query,
        chat_history,
        enable_reranker,
        enable_web_search=enable_web_search,
        selected_sources=selected_sources,
        study_mode=study_mode,
    )

    try:
        final_state = get_compiled_graph().invoke(initial_state, config=run_config)
    except Exception:
        logger.exception("[Graph] Pipeline failed")
        return None

    logger.info(
        "[Total] %.1fs source=%s docs=%d",
        time.time() - total_start,
        final_state.get("source_type", "local"),
        len(final_state.get("retrieved_docs", [])),
    )

    return {
        "run_id": str(run_id),
        "answer": final_state.get("answer", "I couldn't generate an answer."),
        "context": final_state.get("retrieved_docs", []),
        "source_type": final_state.get("source_type", "local"),
        "timings": final_state.get("timings", {}),
        "retrieval_confidence": final_state.get("retrieval_confidence"),
    }
