import os
import re
from pathlib import Path

import streamlit as st

from backend import config
from backend.logger import get_logger
from backend.observability import is_tracing_enabled
from backend.utils import clear_all_data, has_indexed_data
from backend.vectordb import add_documents, delete_source, get_indexed_sources, is_pinecone_configured

logger = get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
MAX_FILE_SIZE_BYTES = config.MAX_FILE_SIZE_MB * 1024 * 1024


def _sanitize_filename(name: str) -> str:
    safe = re.sub(r"[^\w.\- ]", "_", name)
    safe = safe.lstrip(".").strip()
    return Path(safe).name or "upload"


def _ingest_files(uploaded_files) -> None:
    """Load, chunk, and index uploaded local documents into Pinecone."""
    from backend.chunker import chunk_documents
    from backend.loader import load_documents

    if not is_pinecone_configured():
        st.error("⚠️ Set `PINECONE_API_KEY` in `.env` before indexing documents.")
        return

    if not uploaded_files:
        st.warning("Upload at least one PDF, TXT, MD, or CSV file first.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    all_raw_docs = []

    with st.spinner("📄 Reading documents..."):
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
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            all_raw_docs.extend(load_documents(str(file_path)))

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

        # ── Retrieval Settings ────────────────────────────────────────────────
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

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Library Management ────────────────────────────────────────────────
        st.markdown("#### 🗂️ Your Library")
        if not is_pinecone_configured():
            st.caption("⚠️ `PINECONE_API_KEY` not set in `.env`.")
        elif has_indexed_data():
            st.markdown(
                '<span class="status-dot status-active"></span> **Documents indexed**',
                unsafe_allow_html=True,
            )
            with st.expander("Manage Sources", expanded=False):
                indexed_sources = get_indexed_sources()
                if not indexed_sources:
                    st.info("Library is empty.")
                for source in indexed_sources:
                    col_name, col_del = st.columns([4, 1])
                    col_name.caption(f"📄 {source}")
                    if col_del.button("❌", key=f"del_{source}", help="Delete this document"):
                        if delete_source(source):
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
            project = os.getenv("LANGCHAIN_PROJECT", "Study_Assistant")
            st.caption(f"✅ Tracing active (`{project}`)")
        else:
            st.caption("⏸️ Set `LANGCHAIN_TRACING_V2=true` in `.env` to trace.")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear Library", use_container_width=True):
            if clear_all_data():
                st.cache_resource.clear()
                st.session_state.messages = []
                st.rerun()
