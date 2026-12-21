"""
Public entry points for executing and streaming the Agentic RAG pipeline.
"""

import queue
import threading
import time
from typing import Generator

from backend.graph import get_compiled_graph
from backend.logger import get_logger

logger = get_logger(__name__)

NODE_LABELS: dict[str, str] = {
    "cache_check": "⚡ Checking cache...",
    "guardrail": "🛡️ Checking guardrails...",
    "router": "🔀 Routing query...",
    "retriever": "📂 Retrieving documents...",
    "evaluate_retrieval": "📊 Evaluating retrieval...",
    "rewrite_query": "✏️ Rewriting query...",
    "web_search": "🌐 Searching the web...",
    "generate_answer": "✍️ Generating answer...",
    "cache_store": "💾 Caching result...",
}


def _build_initial_state(
    query: str,
    chat_history: list | None,
    user_id: str = "public",
    enable_reranker: bool | None = None,
    token_queue=None,
) -> dict:
    """Create a fully initialised AgentState dict."""
    return {
        "query": query,
        "search_query": query,
        "chat_history": chat_history or [],
        "user_id": user_id,
        "enable_reranker": enable_reranker,
        "guardrail_result": "",
        "guardrail_reason": "",
        "retrieved_docs": [],
        "reranker_scores": [],
        "target_sources": [],
        "rewritten_query": "",
        "retrieval_attempts": 0,
        "retrieval_confidence": None,
        "answer": "",
        "strategy": "",
        "source_type": "",
        "needs_web_search": False,
        "web_search_attempted": False,
        "cache_hit": False,
        "timings": {},
        "token_queue": token_queue,
    }


def stream_agentic_response(
    query: str,
    chat_history: list | None = None,
    session_id: str = "default",
    user_id: str = "public",
    enable_reranker: bool | None = None,
) -> Generator[tuple[str, object], None, None]:
    """Run the graph in a worker thread and yield node/token events in real time.

    Unlike draining a queue after ``graph.stream(stream_mode="updates")``,
    running the graph in a background thread lets ``answer_node`` emit each
    ``("token", text)`` event to the caller the instant it arrives from Groq.
    """
    total_start = time.time()
    event_q: queue.Queue = queue.Queue()
    initial_state = _build_initial_state(
        query=query,
        chat_history=chat_history,
        user_id=user_id,
        enable_reranker=enable_reranker,
        token_queue=event_q,
    )
    final_state = initial_state.copy()
    graph = get_compiled_graph()

    def _run_graph() -> None:
        try:
            for chunk in graph.stream(initial_state, stream_mode="updates"):
                node_name = next(iter(chunk))
                updates = chunk[node_name]
                event_q.put(("__node__", (node_name, updates)))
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
            "source_type": source_type,
            "docs": docs,
            "elapsed": elapsed,
            "timings": timings,
            "retrieval_confidence": confidence,
        },
    )


def get_agentic_response(
    query: str,
    chat_history: list | None = None,
    session_id: str = "default",
    user_id: str = "public",
    enable_reranker: bool | None = None,
) -> dict | None:
    """Synchronous non-streaming pipeline entry point."""
    total_start = time.time()
    initial_state = _build_initial_state(query, chat_history, user_id, enable_reranker=enable_reranker)

    try:
        final_state = get_compiled_graph().invoke(initial_state)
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
        "answer": final_state.get("answer", "I couldn't generate an answer."),
        "context": final_state.get("retrieved_docs", []),
        "source_type": final_state.get("source_type", "local"),
        "timings": final_state.get("timings", {}),
        "retrieval_confidence": final_state.get("retrieval_confidence"),
    }


def generate_followup_questions(query: str, answer: str) -> list[str]:
    """Generate up to 3 concise follow-up questions from a Q&A pair."""
    from langchain_core.prompts import ChatPromptTemplate
    from backend import config
    from backend.llm import get_llm

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Produce exactly 3 short follow-up questions a curious user might ask next.\n"
            "Each line must start with '- ' and be under 12 words. Return ONLY those 3 lines.",
        ),
        ("human", "Question: {query}\n\nAnswer (summary): {answer}"),
    ])

    try:
        llm = get_llm(model_name=config.ROUTER_LLM_MODEL)
        result = (prompt | llm).invoke({"query": query, "answer": answer[:600]})
        return [
            line.lstrip("- ").strip()
            for line in result.content.strip().splitlines()
            if line.strip().startswith("-")
        ][:3]
    except Exception as exc:
        logger.warning("[Followup] Generation failed: %s", exc)
        return []
