import os
import uuid

import streamlit as st

from backend.logger import get_logger
from backend.rag import NODE_LABELS
from backend.utils import has_qdrant_data

logger = get_logger(__name__)

BADGE_MAP = {
    "llm_knowledge": ("🧠 LLM Knowledge", "badge-llm"),
    "targeted_search": ("🎯 Targeted Search", "badge-target"),
    "local": ("📂 All Documents", "badge-docs"),
    "web": ("🌐 Web Search", "badge-web"),
    "hybrid_web": ("🌐 Web + Documents", "badge-web"),
    "cached": ("⚡ Cached", "badge-llm"),
    "guardrail": ("🛡️ Blocked", "badge-web"),
}

_NODE_DISPLAY_NAMES = {
    "cache_check": "Cache",
    "guardrail": "Guardrail",
    "router": "Router",
    "retriever": "Retriever",
    "evaluate_retrieval": "Eval",
    "rewrite_query": "Rewrite",
    "web_search": "Web Search",
    "generate_answer": "LLM",
    "cache_store": "Cache Store",
}


def _badge_class(badge_text: str) -> str:
    lower = badge_text.lower()
    if "llm" in lower or "cached" in lower:
        return "badge-llm"
    if "targeted" in lower:
        return "badge-target"
    if "web" in lower or "blocked" in lower:
        return "badge-web"
    return "badge-docs"


def _render_confidence_badge(confidence: float | None, source_type: str) -> None:
    """Render confidence bar only when calibrated by the cross-encoder."""
    if confidence is None or source_type not in {"local", "targeted_search"}:
        return

    if confidence >= 0.65:
        color, label = "#22c55e", "High"
    elif confidence >= 0.35:
        color, label = "#f59e0b", "Medium"
    else:
        color, label = "#ef4444", "Low"

    pct = int(confidence * 100)
    st.markdown(
        f'<div class="confidence-wrap">'
        f'  <span class="confidence-label">Relevance</span>'
        f'  <div class="confidence-track">'
        f'    <div class="confidence-fill" style="width:{pct}%;background:{color};"></div>'
        f'  </div>'
        f'  <span class="confidence-text" style="color:{color};">{label} {pct}%</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_latency(timings: dict, total: float) -> None:
    if not timings:
        return
    parts = [
        f"{_NODE_DISPLAY_NAMES.get(node, node)} **{t}s**"
        for node, t in timings.items()
        if node in _NODE_DISPLAY_NAMES
    ]
    if parts:
        st.caption(f"⏱️ {total:.1f}s total  ·  " + "  ·  ".join(parts))


def _render_followup_chips(followups: list[str], key_prefix: str) -> None:
    if not followups:
        return
    st.markdown('<div class="followup-header">💡 You might also ask</div>', unsafe_allow_html=True)
    cols = st.columns(len(followups))
    for i, (col, question) in enumerate(zip(cols, followups)):
        with col:
            if st.button(question, key=f"{key_prefix}_fu_{i}", use_container_width=True):
                st.session_state.pending_followup = question
                st.rerun()


def render_chat_interface() -> None:
    """Render the main chat interface with live token streaming."""
    st.markdown('<h1 class="main-title">Chat with your Sources</h1>', unsafe_allow_html=True)
    subtitle = (
        '<p class="main-subtitle">🟢 Sources indexed — ask anything about your documents</p>'
        if has_qdrant_data()
        else '<p class="main-subtitle">💡 Upload sources in the sidebar, or just chat — I\'ll use my own knowledge</p>'
    )
    st.markdown(subtitle, unsafe_allow_html=True)

    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state:
        st.session_state.messages = []

    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            st.markdown(
                """
                <div style="text-align: center; padding: 80px 20px; color: #64748b;">
                    <div style="font-size: 3rem; margin-bottom: 16px;">🧠</div>
                    <div style="font-size: 1.1rem; font-weight: 500; color: #94a3b8; margin-bottom: 8px;">
                        Agentic RAG Assistant
                    </div>
                    <div style="font-size: 0.85rem; max-width: 400px; margin: 0 auto; line-height: 1.6;">
                        Ask me anything — I'll intelligently route your query to the right source.<br>
                        <span style="color: #6366f1;">Documents</span> ·
                        <span style="color: #a78bfa;">LLM Knowledge</span> ·
                        <span style="color: #fbbf24;">Web Search</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    badge = msg.get("source_badge", "")
                    if badge:
                        st.markdown(
                            f'<span class="source-badge {_badge_class(badge)}">{badge}</span>',
                            unsafe_allow_html=True,
                        )
                    _render_confidence_badge(msg.get("retrieval_confidence"), msg.get("source_type", ""))
                    if msg.get("timings"):
                        _render_latency(msg["timings"], msg.get("elapsed", 0))
                    if msg.get("followups"):
                        _render_followup_chips(msg["followups"], key_prefix=f"hist_{idx}")

    chat_input = st.chat_input("Ask a question across all your documents...")
    prompt_to_run = st.session_state.pop("pending_followup", None) or chat_input

    if prompt_to_run:
        st.session_state.messages.append({"role": "user", "content": prompt_to_run})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt_to_run)
            with st.chat_message("assistant"):
                _handle_query(prompt_to_run)


def _handle_query(prompt: str) -> None:
    """Stream pipeline progress and tokens live into the chat UI."""
    from backend.rag import generate_followup_questions, stream_agentic_response

    chat_history = st.session_state.messages[:-1]
    session_id = st.session_state.session_id
    enable_reranker = st.session_state.get("enable_reranker", False)

    answer = ""
    meta = {}
    had_error = False
    answer_placeholder = st.empty()
    streaming_text = ""

    with st.status("🔍 Thinking...", expanded=True) as status:
        try:
            for event_type, data in stream_agentic_response(
                query=prompt,
                chat_history=chat_history,
                session_id=session_id,
                enable_reranker=enable_reranker,
            ):
                if event_type == "node":
                    status.update(label=NODE_LABELS.get(data, f"⚙️ {data}..."))
                elif event_type == "token":
                    streaming_text += data
                    answer_placeholder.markdown(streaming_text + " ▌")
                elif event_type == "answer":
                    answer = data
                    if answer:
                        answer_placeholder.markdown(answer)
                    else:
                        streaming_text = ""
                        answer_placeholder.empty()
                elif event_type == "meta":
                    meta = data
                elif event_type == "error":
                    st.error(data)
                    had_error = True
                    break

            if not had_error:
                status.update(
                    label=f"✅ Done in {meta.get('elapsed', 0):.1f}s",
                    state="complete",
                    expanded=False,
                )
        except Exception as exc:
            logger.exception("Chat stream error")
            st.error(f"An error occurred ({type(exc).__name__}). Please try again.")
            had_error = True

    if had_error or not answer:
        if not had_error:
            st.warning("Upload sources or ask a general question.")
        st.session_state.messages.append({"role": "assistant", "content": answer or "No response."})
        return

    source_type = meta.get("source_type", "")
    badge_text, badge_class = BADGE_MAP.get(source_type, ("📂 Documents", "badge-docs"))
    st.markdown(
        f'<span class="source-badge {badge_class}">{badge_text}</span>',
        unsafe_allow_html=True,
    )

    confidence = meta.get("retrieval_confidence")
    _render_confidence_badge(confidence, source_type)

    timings = meta.get("timings", {})
    elapsed = meta.get("elapsed", 0)
    _render_latency(timings, elapsed)

    docs = meta.get("docs", [])
    if docs:
        with st.expander("📋 Sources & Metadata"):
            for i, doc in enumerate(docs):
                src = doc.metadata.get("source", "Unknown")
                ftype = doc.metadata.get("file_type", "unknown")
                origin = doc.metadata.get("origin", "local")
                icon = "🌐" if origin == "web" else "📄"
                st.caption(f"**Source {i + 1}** · {icon} `{ftype}` · {os.path.basename(str(src))}")
                st.text(doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""))
                if i < len(docs) - 1:
                    st.markdown("---")

    should_suggest_followups = (
        source_type != "guardrail"
        and len(prompt.strip()) > 15
        and not (source_type == "web" and not docs)
    )
    followups = generate_followup_questions(prompt, answer) if should_suggest_followups else []
    msg_idx = len(st.session_state.messages)
    _render_followup_chips(followups, key_prefix=f"new_{msg_idx}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "source_badge": badge_text,
        "source_type": source_type,
        "context": docs,
        "timings": timings,
        "elapsed": elapsed,
        "retrieval_confidence": confidence,
        "followups": followups,
    })
