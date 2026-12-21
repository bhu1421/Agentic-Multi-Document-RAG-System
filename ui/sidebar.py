import os
import re
from pathlib import Path

import streamlit as st

from backend import config
from backend.logger import get_logger
from backend.utils import clear_all_data, has_qdrant_data
from backend.vectordb import bump_corpus_version, delete_source, get_indexed_sources

logger = get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
MAX_FILE_SIZE_BYTES = config.MAX_FILE_SIZE_MB * 1024 * 1024


def _sanitize_filename(name: str) -> str:
    """Strip path components and unsafe characters from uploaded filenames."""
    safe = re.sub(r"[^\w.\- ]", "_", name)
    safe = safe.lstrip(".").strip()
    return Path(safe).name or "upload"


def _ingest_sources(uploaded_files, web_urls_input: str, github_url_input: str) -> None:
    """Load, chunk, and index all provided sources into Qdrant."""
    from backend.chunker import chunk_documents
    from backend.loader import load_documents, load_github_repo, load_web_urls
    from backend.vectordb import get_vector_store

    all_raw_docs = []

    if uploaded_files:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with st.spinner("📄 Loading files..."):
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

    if web_urls_input.strip():
        urls = [u.strip() for u in web_urls_input.splitlines() if u.strip()]
        with st.spinner(f"🌐 Scraping {len(urls)} URL(s)..."):
            all_raw_docs.extend(load_web_urls(urls))

    if github_url_input.strip():
        with st.spinner("🔗 Cloning repo..."):
            all_raw_docs.extend(load_github_repo(github_url_input.strip()))

    if not all_raw_docs:
        st.warning("No valid sources provided or parsed.")
        return

    with st.spinner("✂️ Chunking..."):
        chunks = chunk_documents(all_raw_docs)
    if not chunks:
        st.warning("No readable text extracted.")
        return

    with st.spinner(f"🧮 Embedding {len(chunks)} chunks..."):
        try:
            store = get_vector_store()
            store.add_documents(chunks)
            bump_corpus_version()
            logger.info("[Qdrant] Stored %d chunks.", len(chunks))
        except Exception as exc:
            logger.exception("[Qdrant] Indexing failed")
            st.error(f"⚠️ Failed to index sources: {exc}")
            return

    st.success(f"✅ {len(all_raw_docs)} source(s) → {len(chunks)} chunks indexed")


def render_sidebar() -> None:
    """Render ingestion controls, per-session settings, and DB management."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-section"><h3>🧠 Agentic RAG</h3>'
            "<p>Multi-source retrieval with intelligent routing</p></div>",
            unsafe_allow_html=True,
        )

        # ── Data Ingestion ────────────────────────────────────────────────────
        st.markdown("#### 📥 Add Data Sources")
        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt", "md", "csv"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            st.caption(f"📎 {len(uploaded_files)} file(s) selected")

        web_urls_input = st.text_area(
            "🌐 Website URLs",
            placeholder="https://example.com/article\nhttps://docs.example.com",
            height=80,
        )
        github_url_input = st.text_input(
            "🔗 GitHub Repository",
            placeholder="https://github.com/user/repo",
        )

        # ── Retrieval Settings (per-session, never mutates os.environ) ────────
        st.markdown("#### ⚙️ Retrieval Settings")
        enable_reranker = st.toggle(
            "⚡ Cross-Encoder Reranking",
            value=st.session_state.get("enable_reranker", False),
            help=(
                f"Uses {config.RERANKER_MODEL} to re-score chunks and enable "
                "calibrated confidence bars. Adds ~1–3s latency on CPU."
            ),
        )
        st.session_state["enable_reranker"] = enable_reranker
        st.caption(
            "🎯 Reranker ON — higher accuracy, calibrated confidence"
            if enable_reranker
            else "⚡ Reranker OFF — faster response"
        )

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        if st.button("⚡ Process All Sources", use_container_width=True, type="primary"):
            _ingest_sources(uploaded_files, web_urls_input, github_url_input)

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Database Status (expander keeps delete buttons working on rerun) ──
        st.markdown("#### 🗄️ Database")
        if has_qdrant_data():
            st.markdown(
                '<span class="status-dot status-active"></span> **Sources indexed**',
                unsafe_allow_html=True,
            )
            with st.expander("📋 Manage Sources", expanded=False):
                indexed_sources = get_indexed_sources()
                if not indexed_sources:
                    st.info("Collection is empty.")
                for source in indexed_sources:
                    display_name = (
                        source if str(source).startswith("http") else os.path.basename(str(source))
                    )
                    col_name, col_del = st.columns([4, 1])
                    col_name.caption(f"📄 {display_name}")
                    if col_del.button("❌", key=f"del_{source}", help="Delete this source"):
                        if delete_source(source):
                            st.rerun()
        else:
            st.markdown(
                '<span class="status-dot status-empty"></span> No sources indexed',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        # ── Observability (read-only status from env config) ──────────────────
        st.markdown("#### 🔭 Observability")
        tracing_active = (
            os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
            and bool(os.getenv("LANGCHAIN_API_KEY"))
        )
        if tracing_active:
            project = os.getenv("LANGCHAIN_PROJECT", "Agentic_RAG_System")
            st.caption(f"✅ LangSmith tracing active (`{project}`)")
        else:
            st.caption("⏸️ Set `LANGCHAIN_TRACING_V2=true` & `LANGCHAIN_API_KEY` in `.env` to trace.")

        st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

        if st.button("🗑️ Clear Database", use_container_width=True):
            if clear_all_data():
                st.cache_resource.clear()
                st.session_state.messages = []
                st.rerun()
