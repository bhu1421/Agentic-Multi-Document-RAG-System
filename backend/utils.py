"""
Pure backend utility helpers (no UI / Streamlit imports).
"""

import os
import shutil
import stat

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)


def get_device() -> str:
    """Return the best available compute device for local HF models."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def has_indexed_data() -> bool:
    """Lightweight check for whether any documents are tracked locally."""
    from backend.vectordb import read_sources_manifest

    return bool(read_sources_manifest())


def _force_remove_readonly(func, path, _excinfo) -> None:
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clear_all_data() -> bool:
    """Clear the Pinecone namespace, remove uploaded files, and reset caches."""
    from backend.retrieval import get_reranker
    from backend.vectordb import (
        clear_index,
        get_embeddings,
        get_pinecone_client,
        get_pinecone_index,
    )

    cleared = False
    try:
        clear_index()
        cleared = True
    except Exception as exc:
        logger.error("[Utils] Failed to clear Pinecone namespace: %s", exc)

    if os.path.exists(config.UPLOAD_DIR):
        try:
            shutil.rmtree(config.UPLOAD_DIR, onerror=_force_remove_readonly)
            os.makedirs(config.UPLOAD_DIR, exist_ok=True)
            cleared = True
            logger.info("[Utils] Cleared folder: %s", config.UPLOAD_DIR)
        except OSError as exc:
            logger.error("[Utils] Failed to clear '%s': %s", config.UPLOAD_DIR, exc)

    if cleared:
        get_pinecone_index.cache_clear()
        get_pinecone_client.cache_clear()
        get_embeddings.cache_clear()
        get_reranker.cache_clear()

    return cleared
