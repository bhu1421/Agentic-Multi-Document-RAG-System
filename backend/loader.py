"""
Local document loader for the Personal Document & Study Assistant.

Supports PDF (with 0-based page metadata), TXT, Markdown, and CSV.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import CSVLoader, PyMuPDFLoader, TextLoader

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)

DATA_DIR = Path(config.UPLOAD_DIR)
DATA_DIR.mkdir(exist_ok=True)


def load_documents(file_path: str):
    """Load a local document (.pdf, .txt, .md, .csv) and normalise its source name."""
    ext = os.path.splitext(file_path)[1].lower()

    try:
        if ext == ".pdf":
            loader = PyMuPDFLoader(file_path)
        elif ext in (".txt", ".md"):
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".csv":
            loader = CSVLoader(file_path)
        else:
            logger.warning("[Loader] Unsupported file extension: %s", ext)
            return []

        docs = loader.load()
        filename = os.path.basename(file_path)
        for doc in docs:
            doc.metadata["source"] = filename
        logger.info("[Loader] Loaded %d doc(s) from '%s'", len(docs), filename)
        return docs
    except Exception as exc:
        logger.error("[Loader] Error loading '%s': %s", file_path, exc)
        return []
