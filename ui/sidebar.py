import os
import re
from pathlib import Path

import streamlit as st

from backend import config
from backend.pipeline import is_tracing_enabled
from backend.retrieval import is_web_search_configured
from backend.vectordb import (
    add_documents,
    clear_all_data,
    delete_source,
    get_indexed_sources,
    has_indexed_data,
    is_pinecone_configured,
)

logger = config.get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
MAX_FILE_SIZE_BYTES = config.MAX_FILE_SIZE_MB * 1024 * 1024


def _sanitize_filename(name: str) -> str:
    safe = re.sub(r"[^\w.\- ]", "_", name)
    safe = safe.lstrip(".").strip()
    return Path(safe).name or "upload"


def _ingest_files(uploaded_files) -> None:
    """Load, chunk, and index uploaded local documents into Pinecone."""
    from backend.ingest import _get_vision_provider, chunk_documents, load_documents

    if not is_pinecone_configured():
        st.error("⚠️ Set `PINECONE_API_KEY` in `.env` before indexing documents.")
        return

    if not uploaded_files:
        st.warning("Upload at least one PDF, TXT, MD, or CSV file first.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_raw_docs = []

    with st.spinner("📄 Reading documents & PDF tables (large PDFs may take ~1–2 min)..."):
        for uploaded_file in uploaded_files:
            if uploaded_file.size > MAX_FILE_SIZE_BYTES:
                size_mb = uploaded_file.size / (1024 * 1024)
                st.error(
                    f"⚠️ **{uploaded_file.name}** is {size_mb:.1f} MB "
                    f"(max {config.MAX_FILE_SIZE_MB} MB). Skipped."
                )
                continue

            safe_name = _sanitize_filename(uploaded_file.name)
            file_path = DATA_DIR / safe_name
            previous_bytes = file_path.read_bytes() if file_path.exists() else None
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            docs = load_documents(str(file_path))
            if not docs:
                if previous_bytes is not None:
                    file_path.write_bytes(previous_bytes)
                    st.warning(f"⚠️ Couldn't read **{uploaded_file.name}**. Kept the previous copy.")
                else:
                    file_path.unlink(missing_ok=True)
                    st.warning(f"⚠️ Couldn't read **{uploaded_file.name}** — skipped and removed.")
                continue

            all_raw_docs.extend(docs)

    if not all_raw_docs:
        st.warning("No readable text extracted from the selected file(s).")
        return

    with st.spinner("✂️ Chunking with page & section metadata..."):
        chunks = chunk_documents(all_raw_docs)
    if not chunks:
        st.warning("No chunks produced.")
        return

    with st.spinner(f"🧮 Embedding & uploading {len(chunks)} passages to Pinecone..."):
        try:
            add_documents(chunks)
            logger.info("[Pinecone] Stored %d chunks.", len(chunks))
        except Exception as exc:
            logger.exception("[Pinecone] Indexing failed")
            st.error(f"⚠️ Failed to index documents: {exc}")
            return

    st.success(f"✅ Indexed {len(all_raw_docs)} page(s)/doc(s) → {len(chunks)} passages")
    visual_pages = sum(1 for d in all_raw_docs if d.metadata.get("has_visual"))
    if visual_pages and _get_vision_provider() is None:
        st.info(
            f"🖼️ Found **{visual_pages}** page(s) with images/diagrams. "
            "Add `GEMINI_API_KEY` or `OPENAI_API_KEY` in `.env` and re-upload to caption them."
        )


def render_sidebar() -> None:
    """Render document upload, reranker setting, source management, and tracing status."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-section"><h3>📚 Study Assistant</h3>'
            "<p>Grounded Q&amp;A with inline page citations</p></div>",
            unsafe_allow_html=True,
        )

        # ── Document Upload ───────────────────────────────────────────────────
        st.markdown("#### 📥 Add Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF, TXT, Markdown, or CSV",
            type=["pdf", "txt", "md", "csv"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            st.caption(f"📎 {len(uploaded_files)} file(s) selected")

        if st.button("⚡ Index Documents", use_container_width=True, type="primary"):
            _ingest_files(uploaded_files)

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Study Mode & Retrieval ────────────────────────────────────────────
        st.markdown("#### 🎓 Study Mode")
        study_modes = list(config.STUDY_MODES.keys())
        current_mode = st.session_state.get("study_mode", config.DEFAULT_STUDY_MODE)
        if current_mode not in study_modes:
            current_mode = config.DEFAULT_STUDY_MODE
        st.session_state["study_mode"] = st.selectbox(
            "Answer style",
            options=study_modes,
            index=study_modes.index(current_mode),
            label_visibility="collapsed",
        )

        st.markdown("#### ⚙️ Retrieval")
        enable_reranker = st.toggle(
            "Cross-Encoder Reranking",
            value=st.session_state.get("enable_reranker", config.DEFAULT_ENABLE_RERANKER),
            help=(
                f"Uses lightweight {config.RERANKER_MODEL} (~80 MB) for higher precision "
                "and calibrated relevance scores."
            ),
        )
        st.session_state["enable_reranker"] = enable_reranker

        web_ready = is_web_search_configured()
        enable_web_search = st.toggle(
            "Allow Web Search Fallback",
            value=st.session_state.get("enable_web_search", config.DEFAULT_ENABLE_WEB_SEARCH) if web_ready else False,
            disabled=not web_ready,
            help=(
                "When ON and TAVILY_API_KEY is set, uses Tavily if a question isn't in your docs "
                "or routes to general knowledge. Turn OFF for strict doc-only refusals."
            ),
        )
        st.session_state["enable_web_search"] = enable_web_search
        if not web_ready:
            st.caption("⏸️ Add `TAVILY_API_KEY` in `.env` to enable web fallback.")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Library Management ────────────────────────────────────────────────
        st.markdown("#### 🗂️ Your Library")
        if not is_pinecone_configured():
            st.caption("⚠️ `PINECONE_API_KEY` not set in `.env`.")
        elif has_indexed_data():
            indexed_sources = get_indexed_sources()
            st.markdown(
                '<span class="status-dot status-active"></span> **Documents indexed**',
                unsafe_allow_html=True,
            )
            prev_selected = st.session_state.get("selected_sources", [])
            valid_selected = [s for s in prev_selected if s in indexed_sources]
            selected = st.multiselect(
                "Search scope (leave empty for all)",
                options=indexed_sources,
                default=valid_selected,
                placeholder="All documents",
            )
            st.session_state["selected_sources"] = selected
            if selected:
                st.caption(f"🎯 Filtering to {len(selected)} document(s)")

            with st.expander("Manage Sources", expanded=False):
                if not indexed_sources:
                    st.info("Library is empty.")
                for source in indexed_sources:
                    col_name, col_del = st.columns([4, 1])
                    col_name.caption(f"📄 {source}")
                    if col_del.button("❌", key=f"del_{source}", help="Delete this document"):
                        if delete_source(source):
                            st.session_state["selected_sources"] = [
                                s for s in st.session_state.get("selected_sources", []) if s != source
                            ]
                            st.rerun()
        else:
            st.markdown(
                '<span class="status-dot status-empty"></span> No documents indexed yet',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Observability ─────────────────────────────────────────────────────
        st.markdown("#### 🔭 LangSmith")
        if is_tracing_enabled():
            project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "Study_Assistant"
            st.caption(f"✅ Tracing active (`{project}`)")
        else:
            st.caption("⏸️ Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to trace.")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear Library", use_container_width=True):
            if clear_all_data():
                st.cache_resource.clear()
                st.session_state.messages = []
                st.rerun()
