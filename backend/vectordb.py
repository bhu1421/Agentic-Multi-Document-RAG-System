"""
Qdrant vector store client, payload indexing, source listing, and deletion.
"""

import functools
import os
import threading
import uuid

from langchain_qdrant import Qdrant

from backend import config
from backend.logger import get_logger
from backend.utils import get_device

logger = get_logger(__name__)

# Lightweight in-process version token used to invalidate BM25 & Redis caches
# whenever documents are added, deleted, or cleared.
_version_lock = threading.Lock()
_corpus_version: str = uuid.uuid4().hex


def get_corpus_version() -> str:
    """Return the current corpus version token."""
    return _corpus_version


def bump_corpus_version() -> str:
    """Advance the corpus version token and clear the cached BM25 index."""
    global _corpus_version
    with _version_lock:
        _corpus_version = uuid.uuid4().hex
        version = _corpus_version

    from backend.bm25 import clear_bm25_cache
    clear_bm25_cache()
    return version


@functools.lru_cache(maxsize=1)
def get_embeddings():
    """Load and cache the sentence-transformer embedding model."""
    from langchain_huggingface import HuggingFaceEmbeddings

    device = get_device()
    logger.info("[Device] %s running on: %s", config.EMBEDDING_MODEL, device.upper())
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": device},
    )


@functools.lru_cache(maxsize=1)
def get_qdrant_client():
    """Create and cache the local on-disk Qdrant client."""
    from qdrant_client import QdrantClient

    os.makedirs(config.QDRANT_PATH, exist_ok=True)
    return QdrantClient(path=config.QDRANT_PATH)


def _ensure_payload_indices(client) -> None:
    """Ensure keyword payload indices exist for filtered lookups (idempotent)."""
    from qdrant_client.http import models

    for field in ("metadata.source", "metadata.file_type", "metadata.parent_id", "metadata.user_id"):
        try:
            client.create_payload_index(
                collection_name=config.COLLECTION_NAME,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        except Exception as exc:
            logger.debug("[Qdrant] Payload index '%s': %s", field, exc)


@functools.lru_cache(maxsize=1)
def get_vector_store() -> Qdrant:
    """Return the cached Qdrant vector store, creating the collection if needed."""
    embeddings = get_embeddings()
    client = get_qdrant_client()

    try:
        info = client.get_collection(config.COLLECTION_NAME)
        existing_vectors = info.config.params.vectors
        existing_dim = getattr(existing_vectors, "size", None)
        if existing_dim is not None and existing_dim != config.EMBEDDING_DIM:
            raise ValueError(
                f"Qdrant collection '{config.COLLECTION_NAME}' has vector dim {existing_dim}, "
                f"but config.EMBEDDING_DIM is {config.EMBEDDING_DIM}. Clear the database to rebuild."
            )
    except ValueError:
        raise
    except Exception:
        from qdrant_client.http.models import Distance, VectorParams

        client.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
        )
        logger.info(
            "[Qdrant] Collection '%s' created (dim=%d).",
            config.COLLECTION_NAME,
            config.EMBEDDING_DIM,
        )

    _ensure_payload_indices(client)
    return Qdrant(client=client, collection_name=config.COLLECTION_NAME, embeddings=embeddings)


def _user_filter(user_id: str | None):
    if not user_id:
        return None
    from qdrant_client.http import models

    return models.Filter(
        must=[models.FieldCondition(key="metadata.user_id", match=models.MatchValue(value=user_id))]
    )


def get_indexed_sources(user_id: str | None = None) -> list[str]:
    """Return sorted unique source names indexed in Qdrant (optionally scoped by user_id)."""
    try:
        client = get_qdrant_client()
        client.get_collection(config.COLLECTION_NAME)

        scroll_filter = _user_filter(user_id)
        sources: set[str] = set()
        offset = None

        while True:
            records, next_offset = client.scroll(
                collection_name=config.COLLECTION_NAME,
                scroll_filter=scroll_filter,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                source = record.payload.get("metadata", {}).get("source")
                if source:
                    clean = str(source) if str(source).startswith("http") else os.path.basename(str(source))
                    if clean:
                        sources.add(clean)
            if next_offset is None:
                break
            offset = next_offset

        return sorted(sources)
    except Exception as exc:
        logger.error("[Qdrant] get_indexed_sources failed: %s", exc)
        return []


def delete_source(source_name: str, user_id: str | None = None) -> bool:
    """Delete all chunks belonging to *source_name* (optionally scoped by user_id)."""
    from qdrant_client.http import models

    try:
        client = get_qdrant_client()
        client.get_collection(config.COLLECTION_NAME)

        scroll_filter = _user_filter(user_id)
        matching_sources: set[str] = set()
        offset = None

        while True:
            records, next_offset = client.scroll(
                collection_name=config.COLLECTION_NAME,
                scroll_filter=scroll_filter,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                stored = record.payload.get("metadata", {}).get("source")
                if not stored:
                    continue
                stored_text = str(stored)
                if stored_text == source_name or os.path.basename(stored_text) == source_name:
                    matching_sources.add(stored_text)
            if next_offset is None:
                break
            offset = next_offset

        if not matching_sources:
            logger.warning("[Qdrant] No indexed chunks found for source: %s", source_name)
            return False

        must_conditions = [
            models.Filter(
                should=[
                    models.FieldCondition(key="metadata.source", match=models.MatchValue(value=src))
                    for src in matching_sources
                ]
            )
        ]
        if user_id:
            must_conditions.append(
                models.FieldCondition(key="metadata.user_id", match=models.MatchValue(value=user_id))
            )

        client.delete(
            collection_name=config.COLLECTION_NAME,
            points_selector=models.FilterSelector(filter=models.Filter(must=must_conditions)),
            wait=True,
        )

        # Only remove the staged file when no remaining local chunks reference it.
        if not str(source_name).startswith("http"):
            remaining, _ = client.scroll(
                collection_name=config.COLLECTION_NAME,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="metadata.source",
                            match=models.MatchValue(value=os.path.basename(source_name)),
                        ),
                        models.FieldCondition(key="metadata.origin", match=models.MatchValue(value="local")),
                    ]
                ),
                limit=1,
                with_payload=False,
                with_vectors=False,
            )
            local_file = os.path.join(config.UPLOAD_DIR, os.path.basename(source_name))
            if not remaining and os.path.isfile(local_file):
                os.remove(local_file)

        bump_corpus_version()
        logger.info("[Qdrant] Deleted source '%s' (%d variant(s))", source_name, len(matching_sources))
        return True
    except Exception as exc:
        logger.error("[Qdrant] delete_source failed for '%s': %s", source_name, exc)
        return False
