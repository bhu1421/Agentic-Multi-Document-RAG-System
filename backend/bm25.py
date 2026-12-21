"""
Cached BM25 sparse retrieval and Reciprocal Rank Fusion (RRF).

The BM25 index is built once per (user_id, corpus_version) and reused across
queries. Ingesting, deleting, or clearing documents calls clear_bm25_cache()
so the index never goes stale without rebuilding on every query.
"""

import re
import threading
import time

from langchain_core.documents import Document
from qdrant_client.http import models

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)

_RE_TOKEN = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "get", "how", "i", "in", "is", "it", "of", "on", "or", "that",
    "the", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "with", "you", "your",
})

# Cache key: (user_id, corpus_version) -> (bm25_index, documents)
_cache_lock = threading.Lock()
_bm25_cache: dict[tuple[str | None, str], tuple[object, list[Document]]] = {}


def _tokenise(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric boundaries, and drop common stopwords."""
    return [tok for tok in _RE_TOKEN.findall(text.lower()) if tok not in _STOPWORDS]


def clear_bm25_cache() -> None:
    """Drop all cached in-memory BM25 indices."""
    with _cache_lock:
        _bm25_cache.clear()


def _get_or_build_index(store, user_id: str | None = None):
    """Return a cached (BM25Okapi, documents) pair for the current corpus version."""
    from rank_bm25 import BM25Okapi
    from backend.vectordb import get_corpus_version

    version = get_corpus_version()
    cache_key = (user_id, version)

    with _cache_lock:
        cached = _bm25_cache.get(cache_key)
        if cached is not None:
            return cached

    t = time.time()
    scroll_filter = None
    if user_id:
        scroll_filter = models.Filter(
            must=[models.FieldCondition(key="metadata.user_id", match=models.MatchValue(value=user_id))]
        )

    all_records = []
    offset = None
    while True:
        records, next_offset = store.client.scroll(
            collection_name=store.collection_name,
            scroll_filter=scroll_filter,
            limit=1000,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        all_records.extend(records)
        if next_offset is None:
            break
        offset = next_offset

    documents: list[Document] = []
    corpus: list[list[str]] = []
    for record in all_records:
        content = record.payload.get("page_content", "")
        metadata = record.payload.get("metadata", {})
        documents.append(Document(page_content=content, metadata=metadata))
        corpus.append(_tokenise(content))

    index = BM25Okapi(corpus) if corpus else None
    entry = (index, documents)

    with _cache_lock:
        # Keep only the latest entry per user_id to bound memory
        stale_keys = [k for k in _bm25_cache if k[0] == user_id]
        for k in stale_keys:
            del _bm25_cache[k]
        _bm25_cache[cache_key] = entry

    logger.info("[BM25] Built index over %d chunks in %.2fs", len(documents), time.time() - t)
    return entry


def bm25_search(
    query: str,
    store,
    target_sources: list[str] | None = None,
    user_id: str | None = None,
    top_k: int | None = None,
) -> list[Document]:
    """Run BM25 keyword search using the cached corpus index."""
    if top_k is None:
        top_k = config.BM25_TOP_K

    index, documents = _get_or_build_index(store, user_id=user_id)
    if index is None or not documents:
        return []

    scores = index.get_scores(_tokenise(query))
    allowed = set(target_sources) if target_sources else None

    ranked = sorted(
        (
            (doc, score)
            for doc, score in zip(documents, scores)
            if score > 0 and (allowed is None or doc.metadata.get("source") in allowed)
        ),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return [doc for doc, _ in ranked[:top_k]]


def reciprocal_rank_fusion(
    dense_docs: list[Document],
    bm25_docs: list[Document],
    k: int | None = None,
    dense_weight: float | None = None,
    bm25_weight: float | None = None,
) -> list[Document]:
    """Merge ranked dense and sparse lists using weighted Reciprocal Rank Fusion (RRF)."""
    if k is None:
        k = config.RRF_K
    if dense_weight is None:
        dense_weight = config.RRF_DENSE_WEIGHT
    if bm25_weight is None:
        bm25_weight = config.RRF_BM25_WEIGHT

    doc_map: dict[str, Document] = {}
    score_map: dict[str, float] = {}

    for weight, docs in ((dense_weight, dense_docs), (bm25_weight, bm25_docs)):
        if weight <= 0:
            continue
        for rank, doc in enumerate(docs, start=1):
            chunk_id = doc.metadata.get("chunk_id") or f"unknown_{id(doc)}"
            rrf_score = weight / (k + rank)
            if chunk_id in score_map:
                score_map[chunk_id] += rrf_score
            else:
                score_map[chunk_id] = rrf_score
                doc_map[chunk_id] = doc

    ordered = sorted(score_map.items(), key=lambda item: item[1], reverse=True)
    fused_docs = [doc_map[chunk_id] for chunk_id, _ in ordered]

    logger.info(
        "[RRF] Fused %d dense (w=%.2f) + %d BM25 (w=%.2f) → %d unique docs",
        len(dense_docs),
        dense_weight,
        len(bm25_docs),
        bm25_weight,
        len(fused_docs),
    )
    return fused_docs
