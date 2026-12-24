"""
Document loading and chunking (PDF with Markdown tables + optional vision captioning, TXT, MD, CSV).

Stage 1 (always on, free & local):
    Uses ``pymupdf4llm`` to preserve PDF Markdown tables and headings per page.
    Falls back to ``PyMuPDFLoader`` if ``pymupdf4llm`` is unavailable or errors.

Stage 2 (optional, activates automatically when a vision API key is set):
    Pages containing embedded images or very little text are rendered to PNG
    and captioned once at ingestion time via ``GEMINI_API_KEY`` or an
    OpenAI-compatible key (``VISION_API_KEY`` / ``OPENAI_API_KEY``).
"""

import base64
import os
import uuid
from pathlib import Path

from langchain_community.document_loaders import CSVLoader, PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from backend import config

logger = config.get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
DATA_DIR.mkdir(exist_ok=True)

_VISION_PROMPT = (
    "Transcribe all visible text, tables (as Markdown), numbers, and equations from this PDF page. "
    "For any diagram, chart, or flowchart, describe its components, labels, and relationships clearly. "
    "Return only the factual content — no preamble. If the page is genuinely blank, return BLANK."
)


def _get_vision_provider() -> tuple[str, str, str] | None:
    """Return (provider, api_key, model) if a vision key is configured, else None."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return ("gemini", gemini_key, config.VISION_MODEL or "gemini-2.5-flash")

    openai_key = (os.getenv("VISION_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    if openai_key:
        return ("openai", openai_key, config.VISION_MODEL or "gpt-4o-mini")

    return None


def _caption_png_bytes(png_bytes: bytes, provider: str, api_key: str, model: str) -> str:
    """Send a rendered PDF page PNG to Gemini or an OpenAI-compatible vision API."""
    import requests

    encoded = base64.b64encode(png_bytes).decode("ascii")

    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "contents": [{
                "parts": [
                    {"text": _VISION_PROMPT},
                    {"inline_data": {"mime_type": "image/png", "data": encoded}},
                ]
            }]
        }
        resp = requests.post(url, params={"key": api_key}, json=payload, timeout=config.VISION_TIMEOUT_SECONDS)
        resp.raise_for_status()
        candidates = resp.json().get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text = "\n".join(p.get("text", "") for p in parts).strip()
    else:
        url = f"{config.VISION_BASE_URL.rstrip('/')}/chat/completions"
        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": _VISION_PROMPT},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}},
                ],
            }],
            "max_tokens": 800,
        }
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
            timeout=config.VISION_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        choices = resp.json().get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""

    return "" if text.upper() == "BLANK" else text


def _needs_vision(text: str, image_count: int) -> bool:
    """Flag pages with embedded images or almost no extractable text."""
    return image_count > 0 or len(text.strip()) < config.VISION_MIN_TEXT_CHARS


def _load_pdf(file_path: str) -> list[Document]:
    """Extract PDF pages as Markdown (tables intact) and optionally caption visual pages."""
    filename = os.path.basename(file_path)

    # Stage 1: Markdown extraction via pymupdf4llm (tables + headings preserved)
    try:
        import pymupdf
        import pymupdf4llm

        page_chunks = pymupdf4llm.to_markdown(file_path, page_chunks=True)
        pdf_doc = pymupdf.open(file_path)
    except Exception as exc:
        logger.warning("[Ingest] pymupdf4llm failed (%s); falling back to PyMuPDFLoader.", exc)
        docs = PyMuPDFLoader(file_path).load()
        for doc in docs:
            doc.metadata["source"] = filename
        return docs

    vision = _get_vision_provider()
    vision_candidates: list[int] = []
    docs: list[Document] = []
    captioned_count = 0

    try:
        for idx, chunk in enumerate(page_chunks):
            meta = chunk.get("metadata") or {}
            # pymupdf4llm page_number is 1-based; convert to 0-based for app consistency.
            page_num = int(meta["page_number"]) - 1 if isinstance(meta.get("page_number"), int) else idx
            text = (chunk.get("text") or "").strip()
            image_count = len(pdf_doc[page_num].get_images()) if page_num < len(pdf_doc) else 0
            has_visual = _needs_vision(text, image_count)

            if has_visual:
                vision_candidates.append(page_num)
                if vision is not None and captioned_count < config.VISION_MAX_PAGES_PER_PDF:
                    try:
                        pix = pdf_doc[page_num].get_pixmap(dpi=config.VISION_RENDER_DPI)
                        caption = _caption_png_bytes(pix.tobytes("png"), *vision)
                        captioned_count += 1
                        if caption:
                            text = (
                                f"{text}\n\n[Visual / Diagram Notes]\n{caption}"
                                if text
                                else f"[Visual / Diagram Notes]\n{caption}"
                            )
                    except Exception as exc:
                        logger.warning("[Ingest] Vision caption failed for %s p.%d: %s", filename, page_num + 1, exc)

            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={"source": filename, "page": page_num, "has_visual": has_visual},
                    )
                )
    finally:
        pdf_doc.close()

    if vision is None and vision_candidates:
        logger.info(
            "[Ingest] Detected %d image/low-text page(s) in '%s'. "
            "Set GEMINI_API_KEY or OPENAI_API_KEY in .env to caption them.",
            len(vision_candidates),
            filename,
        )
    elif captioned_count:
        logger.info("[Ingest] Captioned %d visual page(s) in '%s' via %s.", captioned_count, filename, vision[0])

    return docs


def load_documents(file_path: str) -> list[Document]:
    """Load a local document (.pdf, .txt, .md, .csv) and normalise its source filename."""
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)

    try:
        if ext == ".pdf":
            docs = _load_pdf(file_path)
            logger.info("[Ingest] Loaded %d page(s) from '%s'", len(docs), filename)
            return docs
        elif ext in (".txt", ".md"):
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".csv":
            loader = CSVLoader(file_path)
        else:
            logger.warning("[Ingest] Unsupported file extension: %s", ext)
            return []

        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = filename
        logger.info("[Ingest] Loaded %d doc(s) from '%s'", len(docs), filename)
        return docs
    except Exception as exc:
        logger.error("[Ingest] Error loading '%s': %s", file_path, exc)
        return []


def _is_table_separator(line: str) -> bool:
    """Return True for a Markdown table separator row like ``|---|---|``."""
    stripped = line.strip()
    return "|" in stripped and set(stripped) <= set("|-: ") and "---" in stripped


def _split_markdown_table(block: str, max_chars: int) -> list[str]:
    """Split an oversized Markdown table at row boundaries, repeating its header."""
    lines = [ln for ln in block.splitlines() if ln.strip()]
    if len(block) <= max_chars or len(lines) < 3 or not _is_table_separator(lines[1]):
        return [block]

    header = f"{lines[0]}\n{lines[1]}"
    chunks: list[str] = []
    current_rows: list[str] = []
    current_len = len(header)

    for row in lines[2:]:
        added_len = len(row) + 1
        if current_rows and current_len + added_len > max_chars:
            chunks.append(header + "\n" + "\n".join(current_rows))
            current_rows = [row]
            current_len = len(header) + added_len
        else:
            current_rows.append(row)
            current_len += added_len

    if current_rows:
        chunks.append(header + "\n" + "\n".join(current_rows))
    return chunks


def _split_preserving_tables(doc: Document, splitter: RecursiveCharacterTextSplitter) -> list[Document]:
    """Split text normally while keeping Markdown table headers on every table chunk."""
    blocks = doc.page_content.split("\n\n")
    out: list[Document] = []
    text_buffer: list[str] = []

    def _flush_buffer() -> None:
        if text_buffer:
            joined = "\n\n".join(text_buffer).strip()
            text_buffer.clear()
            if joined:
                out.extend(splitter.split_documents([Document(page_content=joined, metadata=dict(doc.metadata))]))

    for block in blocks:
        lines = [ln for ln in block.splitlines() if ln.strip()]
        is_table = len(lines) >= 2 and "|" in lines[0] and _is_table_separator(lines[1])
        if is_table:
            _flush_buffer()
            for part in _split_markdown_table(block, config.CHUNK_SIZE):
                out.append(Document(page_content=part, metadata=dict(doc.metadata)))
        else:
            text_buffer.append(block)

    _flush_buffer()
    return out


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split documents into chunks with page numbers and deterministic IDs.

    ``chunk_id`` uses ``"{parent_id}:{chunk_index}"`` so nearby chunks can be
    fetched from Pinecone directly by ID in O(1).
    """
    base_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
    )

    chunks_out: list[Document] = []

    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        file_type = source.split(".")[-1].lower() if "." in source else "unknown"
        parent_id = str(uuid.uuid4())

        if file_type == "md":
            md_docs = md_splitter.split_text(doc.page_content)
            chunks = []
            for md_doc in md_docs:
                md_doc.metadata.update(doc.metadata)
                chunks.extend(_split_preserving_tables(md_doc, base_splitter))
        elif file_type == "pdf":
            chunks = _split_preserving_tables(doc, base_splitter)
        elif file_type == "csv":
            chunks = [doc]
        else:
            chunks = base_splitter.split_documents([doc])

        for chunk_index, chunk in enumerate(chunks):
            section = (
                chunk.metadata.get("Header 1")
                or chunk.metadata.get("Header 2")
                or chunk.metadata.get("Header 3")
            )
            chunk.metadata = {
                "chunk_id": f"{parent_id}:{chunk_index}",
                "chunk_index": chunk_index,
                "parent_id": parent_id,
                "source": source,
                "page": page,
                "section": section,
                "file_type": file_type,
            }
            chunks_out.append(chunk)

    return chunks_out
