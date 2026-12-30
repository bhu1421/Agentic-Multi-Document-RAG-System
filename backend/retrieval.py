"""
Vector search post-processing: O(1) neighbor chunk fetch and fast CPU reranking.
"""

import functools
import math
import os
import time

from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.documents import Document

from backend import config

logger = config.get_logger(__name__)


def should_use_reranker(requested: bool | None = None) -> bool:
    if requested is not None:
        return bool(requested)
    return config.DEFAULT_ENABLE_RERANKER


@functools.lru_cache(maxsize=1)
def get_reranker() -> HuggingFaceCrossEncoder:
    """Load and cache the lightweight CPU-friendly cross-encoder reranker."""
    device = config.get_device()
    logger.info("[Device] %s running on: %s", config.RERANKER_MODEL, device.upper())
    t = time.time()
    model = HuggingFaceCrossEncoder(
        model_name=config.RERANKER_MODEL,
        model_kwargs={"device": device},
    )
    logger.info("[Cache] Reranker loaded in %.1fs", time.time() - t)
    return model


def _sigmoid(score: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(score)))))


def select_top_chunks(
    docs: list[Document],
    scores: list[float],
    max_k: int = config.MAX_RERANKED,
    min_score: float = config.MIN_CHUNK_SCORE,
) -> tuple[list[Document], list[float]]:
    """Rank chunks by cross-encoder score and drop low-relevance noise.

    Always keeps at least the top-1 chunk so downstream refusal logic can
    inspect its confidence score cleanly.
    """
    if not docs:
        return [], []

    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)[:max_k]
    kept = [(doc, float(score)) for doc, score in ranked if _sigmoid(score) >= min_score]
    if not kept:
        doc, score = ranked[0]
        kept = [(doc, float(score))]
    return [doc for doc, _ in kept], [score for _, score in kept]


def _reading_order_key(doc: Document) -> tuple[str, int, int]:
    """None-safe sort key restoring document reading order."""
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
    """Keep every matched chunk and fetch ±neighbor_window siblings directly by ID."""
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


# ── Optional Tavily Web Search Fallback (zero extra SDKs) ─────────────────────

def is_web_search_configured() -> bool:
    """Return True when TAVILY_API_KEY is set."""
    return bool(os.getenv("TAVILY_API_KEY", "").strip())


def search_web_tavily(
    query: str,
    max_results: int = config.TAVILY_MAX_RESULTS,
) -> list[Document]:
    """Run a single Tavily REST search and return results as Documents."""
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key or not query or not query.strip():
        return []

    try:
        import requests

        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": api_key,
                "query": query.strip(),
                "search_depth": "basic",
                "max_results": max_results,
            },
            timeout=config.TAVILY_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        results = resp.json().get("results") or []
    except Exception as exc:
        logger.warning("[WebSearch] Tavily search failed: %s", exc)
        return []

    docs: list[Document] = []
    for item in results:
        content = (item.get("content") or "").strip()
        url = (item.get("url") or "").strip()
        title = (item.get("title") or url or "Web Result").strip()
        if content and url:
            docs.append(
                Document(
                    page_content=content,
                    metadata={"source": title, "url": url, "file_type": "web"},
                )
            )
    logger.info("[WebSearch] Tavily returned %d result(s) for '%s'", len(docs), query[:60])
    return docs
