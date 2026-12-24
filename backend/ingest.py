"""
Document loading and chunking (PDF, TXT, Markdown, CSV).
"""

import os
import uuid
from pathlib import Path

from langchain_community.document_loaders import CSVLoader, PyMuPDFLoader, TextLoader
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from backend import config

logger = config.get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
DATA_DIR.mkdir(exist_ok=True)


def load_documents(file_path: str):
    """Load a local document (.pdf, .txt, .md, .csv) and normalise its source filename."""
    ext = os.path.splitext(file_path)[1].lower()

    try:
        if ext == ".pdf":
            loader = PyMuPDFLoader(file_path)
        elif ext in (".txt", ".md"):
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".csv":
            loader = CSVLoader(file_path)
        else:
            logger.warning("[Ingest] Unsupported file extension: %s", ext)
            return []

        docs = loader.load()
        filename = os.path.basename(file_path)
        for doc in docs:
            doc.metadata["source"] = filename
        logger.info("[Ingest] Loaded %d doc(s) from '%s'", len(docs), filename)
        return docs
    except Exception as exc:
        logger.error("[Ingest] Error loading '%s': %s", file_path, exc)
        return []


def chunk_documents(documents):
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

    chunks_out = []

    for doc in documents:
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        file_type = source.split(".")[-1].lower() if "." in source else "unknown"
        parent_id = str(uuid.uuid4())

        if file_type == "md":
            md_docs = md_splitter.split_text(doc.page_content)
            chunks = base_splitter.split_documents(md_docs)
            for chunk in chunks:
                chunk.metadata.update(doc.metadata)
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
