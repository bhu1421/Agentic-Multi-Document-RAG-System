"""
Vector search, O(1) neighbor chunk expansion, and fast CPU reranking.
"""

import functools
import time

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document

from backend import config
from backend.logger import get_logger
from backend.utils import get_device

logger = get_logger(__name__)


def should_use_reranker(requested: bool | None = None) -> bool:
    """Use explicit per-request flag when provided, otherwise config default."""
    if requested is not None:
        return bool(requested)
    return config.DEFAULT_ENABLE_RERANKER


@functools.lru_cache(maxsize=1)
def get_reranker() -> HuggingFaceCrossEncoder:
    """Load and cache the lightweight CPU-friendly cross-encoder reranker."""
    device = get_device()
    logger.info("[Device] %s running on: %s", config.RERANKER_MODEL, device.upper())
    t = time.time()
    model = HuggingFaceCrossEncoder(
        model_name=config.RERANKER_MODEL,
        model_kwargs={"device": device},
    )
    logger.info("[Cache] Reranker loaded in %.1fs", time.time() - t)
    return model


def _reading_order_key(doc: Document) -> tuple[str, int, int]:
    """None-safe sort key grouping by source and restoring exact reading order."""
    source = str(doc.metadata.get("source", ""))
    page = doc.metadata.get("page")
    page_num = page if isinstance(page, int) else -1
    chunk_index = doc.metadata.get("chunk_index")
    index_num = chunk_index if isinstance(chunk_index, int) else 0
    return (source, page_num, index_num)


def add_neighbor_chunks(
    matched_docs: list[Document],
    fetch_fn=None,
    top_n_parents: int = config.MAX_PARENTS,
    neighbor_window: int = config.NEIGHBOR_WINDOW,
) -> list[Document]:
    """Keep every matched chunk and fetch ±neighbor_window siblings directly by ID.

    Deterministic chunk IDs (``"{parent_id}:{chunk_index}"``) let us fetch
    surrounding passages from Pinecone in a single O(1) ``fetch`` call instead
    of scanning the entire database.
    """
    if not matched_docs:
        return []

    if fetch_fn is None:
        from backend.vectordb import fetch_by_ids
        fetch_fn = fetch_by_ids

    kept_ids: set[str] = set()
    kept_docs: list[Document] = []
    wanted_neighbor_ids: list[str] = []
    seen_parents: set[str] = set()

    def _keep(doc: Document) -> None:
        chunk_id = doc.metadata.get("chunk_id")
        if chunk_id is not None:
            if chunk_id in kept_ids:
                return
            kept_ids.add(chunk_id)
        kept_docs.append(doc)

    # Step 1: Always keep the chunks that directly matched the query.
    for doc in matched_docs:
        if len(kept_docs) >= config.MAX_EXPANDED_CHUNKS:
            break
        _keep(doc)

        pid = doc.metadata.get("parent_id")
        idx = doc.metadata.get("chunk_index")
        if not pid or not isinstance(idx, int):
            continue
        if pid not in seen_parents and len(seen_parents) >= top_n_parents:
            continue
        seen_parents.add(pid)

        for offset in range(-neighbor_window, neighbor_window + 1):
            neighbor_idx = idx + offset
            if offset == 0 or neighbor_idx < 0:
                continue
            neighbor_id = f"{pid}:{neighbor_idx}"
            if neighbor_id not in kept_ids and neighbor_id not in wanted_neighbor_ids:
                wanted_neighbor_ids.append(neighbor_id)

    # Step 2: Fetch neighboring chunks directly by ID up to the hard cap.
    budget = config.MAX_EXPANDED_CHUNKS - len(kept_docs)
    if wanted_neighbor_ids and budget > 0:
        try:
            for neighbor in fetch_fn(wanted_neighbor_ids[:budget]):
                if len(kept_docs) >= config.MAX_EXPANDED_CHUNKS:
                    break
                _keep(neighbor)
        except Exception as exc:
            logger.warning("[NeighborChunks] Failed to fetch neighbors: %s", exc)

    kept_docs.sort(key=_reading_order_key)
    return kept_docs[: config.MAX_EXPANDED_CHUNKS]
