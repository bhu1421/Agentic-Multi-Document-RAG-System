"""
Public entry points for executing and streaming the Personal Document & Study Assistant.
"""

import queue
import threading
import time
import uuid
from typing import Generator

from backend.graph import get_compiled_graph
from backend.logger import get_logger
from backend.observability import build_run_config

logger = get_logger(__name__)

NODE_LABELS: dict[str, str] = {
    "guardrail": "🛡️ Checking query...",
    "contextualize": "💭 Resolving conversation context...",
    "router": "🔀 Choosing strategy...",
    "retriever": "📂 Searching & reranking documents...",
    "evaluate_retrieval": "📊 Scoring relevance...",
    "rewrite_query": "✏️ Refining search query...",
    "generate_answer": "✍️ Writing cited answer...",
}


def _build_initial_state(
    query: str,
    chat_history: list | None,
    enable_reranker: bool | None = None,
    token_queue=None,
) -> dict:
    return {
        "query": query,
        "search_query": query,
        "chat_history": chat_history or [],
        "enable_reranker": enable_reranker,
        "guardrail_result": "",
        "guardrail_reason": "",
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
    session_id: str = "default",
    enable_reranker: bool | None = None,
) -> Generator[tuple[str, object], None, None]:
    """Run the graph in a background thread and yield node/token events live."""
    total_start = time.time()
    run_id = uuid.uuid4()
    run_config = build_run_config(
        run_id=run_id,
        session_id=session_id,
        mode="stream",
        enable_reranker=enable_reranker,
    )
    event_q: queue.Queue = queue.Queue()
    initial_state = _build_initial_state(
        query=query,
        chat_history=chat_history,
        enable_reranker=enable_reranker,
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
                logger.error("[Stream] Pipeline failed for session '%s'", session_id, exc_info=payload)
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

    logger.info(
        "[Stream] session=%s %.1fs source=%s docs=%d timings=%s",
        session_id,
        elapsed,
        source_type,
        len(docs),
        timings,
    )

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
    session_id: str = "default",
    enable_reranker: bool | None = None,
) -> dict | None:
    """Synchronous non-streaming entry point."""
    total_start = time.time()
    run_id = uuid.uuid4()
    run_config = build_run_config(
        run_id=run_id,
        session_id=session_id,
        mode="sync",
        enable_reranker=enable_reranker,
    )
    initial_state = _build_initial_state(query, chat_history, enable_reranker=enable_reranker)

    try:
        final_state = get_compiled_graph().invoke(initial_state, config=run_config)
    except Exception:
        logger.exception("[Graph] Pipeline failed for session '%s'", session_id)
        return None

    logger.info(
        "[Total] session=%s %.1fs source=%s docs=%d",
        session_id,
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
