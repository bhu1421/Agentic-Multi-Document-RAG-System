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


def has_qdrant_data() -> bool:
    """Check whether a local Qdrant DB exists without loading the client."""
    return os.path.isfile(os.path.join(config.QDRANT_PATH, "meta.json"))


def _force_remove_readonly(func, path, _excinfo) -> None:
    """shutil.rmtree error handler for read-only files (common in .git on Windows)."""
    os.chmod(path, stat.S_IWRITE)
    func(path)


def force_close_qdrant() -> None:
    """Close the cached local Qdrant client to release file locks before deletion."""
    try:
        from backend.vectordb import get_qdrant_client

        if get_qdrant_client.cache_info().currsize > 0:
            get_qdrant_client().close()
    except Exception as exc:
        logger.debug("[Utils] Error while closing Qdrant client: %s", exc)

    lock_file = os.path.join(config.QDRANT_PATH, ".lock")
    if os.path.exists(lock_file):
        try:
            os.remove(lock_file)
        except OSError:
            pass


def clear_all_data() -> bool:
    """Delete Qdrant DB, uploaded docs, and cloned repos; reset backend caches.

    Returns True if at least one directory was removed.
    """
    from backend.bm25 import clear_bm25_cache
    from backend.vectordb import (
        bump_corpus_version,
        get_embeddings,
        get_qdrant_client,
        get_vector_store,
    )
    from backend.retrieval import get_reranker

    force_close_qdrant()

    cleared = False
    for folder in (config.QDRANT_PATH, config.UPLOAD_DIR, config.CLONED_REPOS_DIR):
        if not os.path.exists(folder):
            continue
        try:
            shutil.rmtree(folder, onerror=_force_remove_readonly)
            if folder != config.QDRANT_PATH:
                os.makedirs(folder, exist_ok=True)
            cleared = True
            logger.info("[Utils] Cleared folder: %s", folder)
        except OSError as exc:
            logger.error("[Utils] Failed to clear '%s': %s", folder, exc)

    if cleared:
        get_qdrant_client.cache_clear()
        get_vector_store.cache_clear()
        get_embeddings.cache_clear()
        get_reranker.cache_clear()
        clear_bm25_cache()
        bump_corpus_version()

    return cleared
