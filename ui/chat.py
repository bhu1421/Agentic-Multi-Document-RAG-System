import os

import streamlit as st

from backend import config
from backend.pipeline import NODE_LABELS, is_tracing_enabled, submit_feedback
from backend.vectordb import has_indexed_data

logger = config.get_logger(__name__)

BADGE_MAP = {
    "local": ("📂 Your Documents", "badge-docs"),
    "targeted_search": ("🎯 Specific Document", "badge-single"),
    "general_knowledge": ("💡 General Knowledge (not from docs)", "badge-general"),
    "web_search": ("🌐 Web Search (not from docs)", "badge-general"),
}

_NODE_DISPLAY_NAMES = {
    "router": "Route",
    "retriever": "Retrieve+Rerank",
    "evaluate_retrieval": "Score",
    "rewrite_query": "Rewrite",
    "web_search": "Web",
    "generate_answer": "LLM",
}


def _badge_class(badge_text: str) -> str:
    lower = badge_text.lower()
    if "general" in lower or "web" in lower:
        return "badge-general"
    if "specific" in lower:
        return "badge-single"
    if "blocked" in lower:
        return "badge-warn"
    return "badge-docs"


def _render_confidence_badge(confidence: float | None, source_type: str) -> None:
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
        if node in _NODE_DISPLAY_NAMES and t > 0
    ]
    if parts:
        st.caption(f"⏱️ {total:.1f}s total  ·  " + "  ·  ".join(parts))


def _render_feedback_controls(msg: dict, msg_idx: int) -> None:
    run_id = msg.get("run_id")
    if not run_id or not is_tracing_enabled():
        return

    existing = msg.get("feedback")
    if existing is not None:
        st.caption("👍 Feedback sent to LangSmith" if existing == 1.0 else "👎 Feedback sent to LangSmith")
        return

    col_up, col_down, _ = st.columns([1, 1, 10])
    if col_up.button("👍", key=f"fb_up_{msg_idx}", help="Helpful answer (log to LangSmith)"):
        if submit_feedback(run_id, score=1.0):
            msg["feedback"] = 1.0
            st.rerun()
        st.caption("⚠️ Could not send feedback to LangSmith.")
    if col_down.button("👎", key=f"fb_down_{msg_idx}", help="Inaccurate or missing citation (log to LangSmith)"):
        if submit_feedback(run_id, score=0.0):
            msg["feedback"] = 0.0
            st.rerun()
        st.caption("⚠️ Could not send feedback to LangSmith.")


@st.cache_data(show_spinner=False, max_entries=24)
def _render_pdf_page_png(file_path: str, page_index: int, mtime: float) -> bytes | None:
    """Render a single PDF page to PNG bytes (cached by file path, page, and mtime)."""
    del mtime  # Included solely to invalidate cache when a file is re-uploaded.
    try:
        import pymupdf

        with pymupdf.open(file_path) as pdf_doc:
            if not (0 <= page_index < len(pdf_doc)):
                return None
            pix = pdf_doc[page_index].get_pixmap(dpi=130)
            return pix.tobytes("png")
    except Exception as exc:
        logger.warning("[Preview] Failed to render %s p.%d: %s", file_path, page_index + 1, exc)
        return None


def _render_sources(docs: list, msg_idx: int) -> None:
    if not docs:
        return
    seen_previews: set[tuple[str, int]] = set()
    with st.expander(f"📋 Cited Passages ({len(docs)})"):
        for i, doc in enumerate(docs):
            url = doc.metadata.get("url")
            if url:
                title = str(doc.metadata.get("source", url))
                st.markdown(f"🌐 **[{title}]({url})**")
                st.text(doc.page_content[:350] + ("..." if len(doc.page_content) > 350 else ""))
                if i < len(docs) - 1:
                    st.markdown("---")
                continue

            src = os.path.basename(str(doc.metadata.get("source", "Unknown")))
            page = doc.metadata.get("page")
            citation = f"{src}, p.{page + 1}" if isinstance(page, int) else src
            section = f" · §{doc.metadata['section']}" if doc.metadata.get("section") else ""
            st.caption(f"**[{citation}]**{section}")
            st.text(doc.page_content[:350] + ("..." if len(doc.page_content) > 350 else ""))

            if src.lower().endswith(".pdf") and isinstance(page, int) and (src, page) not in seen_previews:
                file_path = os.path.join(config.UPLOAD_DIR, src)
                if os.path.isfile(file_path):
                    seen_previews.add((src, page))
                    if st.toggle(f"👁️ Preview p.{page + 1}", key=f"prev_{msg_idx}_{src}_{page}"):
                        png_bytes = _render_pdf_page_png(file_path, page, os.path.getmtime(file_path))
                        if png_bytes:
                            st.image(png_bytes, caption=citation, use_column_width=True)
                        else:
                            st.caption("⚠️ Could not render page preview.")

            if i < len(docs) - 1:
                st.markdown("---")


def render_chat_interface() -> None:
    """Render the study assistant chat interface with live token streaming."""
    st.markdown('<h1 class="main-title">Personal Document &amp; Study Assistant</h1>', unsafe_allow_html=True)
    subtitle = (
        '<p class="main-subtitle">🟢 Library ready — every document answer includes inline page citations</p>'
        if has_indexed_data()
        else '<p class="main-subtitle">📥 Upload PDFs, notes, or Markdown files in the sidebar to begin</p>'
    )
    st.markdown(subtitle, unsafe_allow_html=True)

    if "messages" not in st.session_state:
        st.session_state.messages = []

    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            st.markdown(
                """
                <div style="text-align: center; padding: 72px 20px; color: #64748b;">
                    <div style="font-size: 3rem; margin-bottom: 16px;">📚</div>
                    <div style="font-size: 1.1rem; font-weight: 500; color: #94a3b8; margin-bottom: 10px;">
                        Study Smarter With Verified Citations
                    </div>
                    <div style="font-size: 0.85rem; max-width: 440px; margin: 0 auto; line-height: 1.7;">
                        Ask follow-up questions naturally — every claim cites its exact file and page.<br>
                        <span style="color: #60a5fa;">“Summarize key takeaways from my PDF”</span><br>
                        <span style="color: #4ade80;">“Quiz me on chapter 2 of my study guide”</span><br>
                        <span style="color: #a78bfa;">“Compare two sections across my notes”</span>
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
                    _render_sources(msg.get("context", []), idx)
                    _render_feedback_controls(msg, idx)

    prompt = st.chat_input("Ask a question about your uploaded documents...")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                _handle_query(prompt)


def _handle_query(prompt: str) -> None:
    from backend.pipeline import stream_answer

    chat_history = st.session_state.messages[:-1]
    enable_reranker = st.session_state.get("enable_reranker", None)
    enable_web_search = st.session_state.get("enable_web_search", config.DEFAULT_ENABLE_WEB_SEARCH)
    selected_sources = st.session_state.get("selected_sources") or None
    study_mode = st.session_state.get("study_mode", config.DEFAULT_STUDY_MODE)

    answer = ""
    meta = {}
    had_error = False
    error_message = ""
    answer_placeholder = st.empty()
    streaming_text = ""

    with st.status("🔍 Thinking...", expanded=True) as status:
        try:
            for event_type, data in stream_answer(
                query=prompt,
                chat_history=chat_history,
                enable_reranker=enable_reranker,
                enable_web_search=enable_web_search,
                selected_sources=selected_sources,
                study_mode=study_mode,
            ):
                if event_type == "node":
                    status.update(label=NODE_LABELS.get(data, f"⚙️ {data}..."))
                elif event_type == "token":
                    streaming_text += data
                    answer_placeholder.markdown(streaming_text + " ▌")
                elif event_type == "answer":
                    answer = data
                    answer_placeholder.markdown(answer)
                elif event_type == "meta":
                    meta = data
                elif event_type == "error":
                    error_message = str(data)
                    st.error(error_message)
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
            error_message = f"An error occurred ({type(exc).__name__}). Please try again."
            st.error(error_message)
            had_error = True

    if had_error or not answer:
        st.session_state.messages.append(
            {"role": "assistant", "content": f"⚠️ {error_message}" if error_message else (answer or "No response.")}
        )
        return

    source_type = meta.get("source_type", "local")
    badge_text, badge_class = BADGE_MAP.get(source_type, ("📂 Your Documents", "badge-docs"))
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
    msg_idx = len(st.session_state.messages)
    _render_sources(docs, msg_idx)

    assistant_msg = {
        "role": "assistant",
        "content": answer,
        "run_id": meta.get("run_id"),
        "source_badge": badge_text,
        "source_type": source_type,
        "context": docs,
        "timings": timings,
        "elapsed": elapsed,
        "retrieval_confidence": confidence,
    }
    st.session_state.messages.append(assistant_msg)
    _render_feedback_controls(assistant_msg, msg_idx)
