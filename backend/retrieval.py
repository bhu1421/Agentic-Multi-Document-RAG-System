"""
Dense MMR, hybrid BM25+RRF, hierarchical parent expansion, and reranking.
"""

import functools
import os
import time

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document
from qdrant_client.http import models

from backend import config
from backend.logger import get_logger
from backend.utils import get_device

logger = get_logger(__name__)


def should_use_reranker(requested: bool | None = None) -> bool:
    """Decide whether to run the cross-encoder reranker.

    Priority:
    1. Explicit per-request ``requested`` boolean (from UI / caller state)
    2. ``ENABLE_RERANKER`` environment variable
    3. Auto-enable only when GPU/MPS acceleration is available
    """
    if requested is not None:
        return bool(requested)

    val = os.getenv("ENABLE_RERANKER", "").lower()
    if val in {"1", "true", "yes"}:
        return True
    if val in {"0", "false", "no"}:
        return False
    return get_device() != "cpu"


@functools.lru_cache(maxsize=1)
def get_reranker() -> HuggingFaceCrossEncoder:
    """Load and cache the cross-encoder reranker model."""
    device = get_device()
    logger.info("[Device] %s running on: %s", config.RERANKER_MODEL, device.upper())
    t = time.time()
    model = HuggingFaceCrossEncoder(
        model_name=config.RERANKER_MODEL,
        model_kwargs={"device": device},
    )
    logger.info("[Cache] Reranker loaded in %.1fs", time.time() - t)
    return model


def _build_qdrant_filter(target_sources=None, metadata_filters=None):
    """Build a Qdrant Filter combining OR source targets with AND metadata filters."""
    must_conditions = []

    if target_sources:
        must_conditions.append(
            models.Filter(
                should=[
                    models.FieldCondition(key="metadata.source", match=models.MatchValue(value=src))
                    for src in target_sources
                ]
            )
        )

    if metadata_filters:
        for key, value in metadata_filters.items():
            if key == "source" or value is None:
                continue
            must_conditions.append(
                models.FieldCondition(key=f"metadata.{key}", match=models.MatchValue(value=value))
            )

    return models.Filter(must=must_conditions) if must_conditions else None


def build_retrieval_pipeline(store, target_sources=None, metadata_filters=None):
    """Build the Qdrant MMR retriever."""
    search_kwargs = {"k": config.TOP_K, "fetch_k": config.FETCH_K}
    qdrant_filter = _build_qdrant_filter(target_sources, metadata_filters)
    if qdrant_filter:
        search_kwargs["filter"] = qdrant_filter
    return store.as_retriever(search_type="mmr", search_kwargs=search_kwargs)


def _reading_order_key(doc: Document) -> tuple[int, int]:
    """None-safe sort key restoring document reading order."""
    page = doc.metadata.get("page")
    page_num = page if isinstance(page, int) else -1
    chunk_index = doc.metadata.get("chunk_index")
    index_num = chunk_index if isinstance(chunk_index, int) else 0
    return (page_num, index_num)


def expand_to_parent_context(
    matched_docs: list[Document],
    store,
    top_n_parents: int = config.MAX_PARENTS,
    user_id: str | None = None,
) -> list[Document]:
    """Fetch sibling chunks sharing the same parent_id in reading order."""
    if not store or not matched_docs:
        return matched_docs

    parent_ids: list[str] = []
    seen_parents: set[str] = set()
    for doc in matched_docs:
        pid = doc.metadata.get("parent_id")
        if pid and pid not in seen_parents:
            seen_parents.add(pid)
            parent_ids.append(pid)
            if len(parent_ids) >= top_n_parents:
                break

    if not parent_ids:
        return matched_docs

    expanded_docs: list[Document] = []
    seen_chunks: set[str] = set()

    for pid in parent_ids:
        must_conditions = [
            models.FieldCondition(key="metadata.parent_id", match=models.MatchValue(value=pid))
        ]
        if user_id:
            must_conditions.append(
                models.FieldCondition(key="metadata.user_id", match=models.MatchValue(value=user_id))
            )

        try:
            records, _ = store.client.scroll(
                collection_name=store.collection_name,
                scroll_filter=models.Filter(must=must_conditions),
                limit=100,
                with_payload=True,
                with_vectors=False,
            )
            siblings = [
                Document(
                    page_content=r.payload.get("page_content", ""),
                    metadata=r.payload.get("metadata", {}),
                )
                for r in records
            ]
            siblings.sort(key=_reading_order_key)

            for doc in siblings:
                chunk_id = doc.metadata.get("chunk_id")
                if chunk_id is None or chunk_id not in seen_chunks:
                    if chunk_id is not None:
                        seen_chunks.add(chunk_id)
                    expanded_docs.append(doc)
        except Exception as exc:
            logger.warning("[HierarchicalRetrieval] Failed to expand parent_id %s: %s", pid, exc)

    return expanded_docs[: config.MAX_EXPANDED_CHUNKS]


def hybrid_retrieve(
    query: str,
    store,
    target_sources: list[str] | None = None,
    user_id: str | None = None,
) -> list[Document]:
    """Run dense MMR + cached BM25 search and fuse results with RRF."""
    from backend.bm25 import bm25_search, reciprocal_rank_fusion

    metadata_filters = {"user_id": user_id} if user_id else None
    dense_docs = build_retrieval_pipeline(store, target_sources, metadata_filters).invoke(query)

    try:
        bm25_docs = bm25_search(
            query=query,
            store=store,
            target_sources=target_sources,
            user_id=user_id,
        )
    except Exception as exc:
        logger.warning("[HybridSearch] BM25 failed (%s) — falling back to dense only", exc)
        return dense_docs

    if not bm25_docs:
        return dense_docs
    if not dense_docs:
        return bm25_docs

    return reciprocal_rank_fusion(dense_docs, bm25_docs)
