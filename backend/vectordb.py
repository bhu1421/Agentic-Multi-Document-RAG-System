"""
Pinecone serverless vector database client, indexing, querying, and deletion.

Uses the official ``pinecone`` SDK directly (no ``langchain-pinecone`` wrapper)
to stay simple and avoid dependency conflicts with ``langchain==0.2.0``.
"""

import functools
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document

from backend import config
from backend.logger import get_logger
from backend.utils import get_device

load_dotenv()

logger = get_logger(__name__)


def _api_key() -> str:
    return os.getenv("PINECONE_API_KEY", config.PINECONE_API_KEY)


def is_pinecone_configured() -> bool:
    """Return True when PINECONE_API_KEY is set."""
    return bool(_api_key())


@functools.lru_cache(maxsize=1)
def get_embeddings():
    """Load and cache the local sentence-transformer embedding model."""
    from langchain_huggingface import HuggingFaceEmbeddings

    device = get_device()
    logger.info("[Device] %s running on: %s", config.EMBEDDING_MODEL, device.upper())
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": device},
    )


@functools.lru_cache(maxsize=1)
def get_pinecone_client():
    """Create and cache the Pinecone SDK client."""
    from pinecone import Pinecone

    api_key = _api_key()
    if not api_key:
        raise ValueError("PINECONE_API_KEY is not set. Add it to your .env file.")
    return Pinecone(api_key=api_key)


@functools.lru_cache(maxsize=1)
def get_pinecone_index():
    """Return the Pinecone Index, creating a serverless index if it does not exist."""
    from pinecone import ServerlessSpec

    pc = get_pinecone_client()
    index_name = os.getenv("PINECONE_INDEX_NAME", config.PINECONE_INDEX_NAME)
    existing = {idx.name for idx in pc.list_indexes()}

    if index_name not in existing:
        cloud = os.getenv("PINECONE_CLOUD", config.PINECONE_CLOUD)
        region = os.getenv("PINECONE_REGION", config.PINECONE_REGION)
        logger.info("[Pinecone] Creating serverless index '%s' (dim=%d, %s/%s)...", index_name, config.EMBEDDING_DIM, cloud, region)
        pc.create_index(
            name=index_name,
            dimension=config.EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
    else:
        desc = pc.describe_index(index_name)
        existing_dim = getattr(desc, "dimension", None)
        if existing_dim is not None and existing_dim != config.EMBEDDING_DIM:
            raise ValueError(
                f"Pinecone index '{index_name}' has dimension {existing_dim}, "
                f"but config.EMBEDDING_DIM is {config.EMBEDDING_DIM}."
            )

    return pc.Index(index_name)


def _namespace() -> str:
    return os.getenv("PINECONE_NAMESPACE", config.PINECONE_NAMESPACE)


def _clean_metadata(chunk: Document) -> dict:
    """Build Pinecone-safe metadata (Pinecone rejects ``None`` values)."""
    meta = {
        "text": chunk.page_content,
        "chunk_id": str(chunk.metadata.get("chunk_id", "")),
        "chunk_index": int(chunk.metadata.get("chunk_index", 0)),
        "parent_id": str(chunk.metadata.get("parent_id", "")),
        "source": os.path.basename(str(chunk.metadata.get("source", "unknown"))),
        "file_type": str(chunk.metadata.get("file_type", "unknown")),
    }
    page = chunk.metadata.get("page")
    if isinstance(page, int):
        meta["page"] = page
    section = chunk.metadata.get("section")
    if section:
        meta["section"] = str(section)
    return meta


def _record_to_document(record_id: str, metadata: dict) -> Document:
    """Convert a Pinecone match/fetched record back into a LangChain Document."""
    text = metadata.get("text", "")
    doc_meta = {k: v for k, v in metadata.items() if k != "text"}
    doc_meta.setdefault("chunk_id", record_id)
    return Document(page_content=text, metadata=doc_meta)


# ── Local source manifest (fast UI listing with zero Pinecone read units) ─────

def read_sources_manifest() -> list[str]:
    """Read sorted indexed filenames tracked in the local manifest."""
    path = Path(config.SOURCES_MANIFEST_PATH)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return sorted(set(str(s) for s in data)) if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write_sources_manifest(sources: set[str]) -> None:
    path = Path(config.SOURCES_MANIFEST_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(sources), indent=2), encoding="utf-8")


# ── Public Vector Operations ──────────────────────────────────────────────────

def add_documents(chunks: list[Document]) -> int:
    """Embed and upsert document chunks into Pinecone in batches."""
    if not chunks:
        return 0

    index = get_pinecone_index()
    vectors_values = get_embeddings().embed_documents([c.page_content for c in chunks])
    namespace = _namespace()
    batch_size = config.PINECONE_UPSERT_BATCH_SIZE

    records = [
        {
            "id": str(chunk.metadata["chunk_id"]),
            "values": embedding,
            "metadata": _clean_metadata(chunk),
        }
        for chunk, embedding in zip(chunks, vectors_values)
    ]

    for start in range(0, len(records), batch_size):
        index.upsert(vectors=records[start : start + batch_size], namespace=namespace)

    sources = set(read_sources_manifest())
    for chunk in chunks:
        src = chunk.metadata.get("source")
        if src:
            sources.add(os.path.basename(str(src)))
    _write_sources_manifest(sources)

    logger.info("[Pinecone] Upserted %d chunks into namespace '%s'.", len(records), namespace)
    return len(records)


def query_similar(
    query: str,
    top_k: int = config.TOP_K,
    target_sources: list[str] | None = None,
) -> list[Document]:
    """Embed *query* and return the top-k matching Documents from Pinecone."""
    index = get_pinecone_index()
    query_vector = get_embeddings().embed_query(query)

    query_filter = None
    if target_sources:
        names = [os.path.basename(s) for s in target_sources]
        query_filter = {"source": {"$in": names}}

    response = index.query(
        vector=query_vector,
        top_k=top_k,
        namespace=_namespace(),
        filter=query_filter,
        include_metadata=True,
    )
    return [
        _record_to_document(match.id, match.metadata or {})
        for match in (response.matches or [])
    ]


def fetch_by_ids(ids: list[str]) -> list[Document]:
    """Fetch specific chunks from Pinecone by their deterministic IDs."""
    if not ids:
        return []

    index = get_pinecone_index()
    response = index.fetch(ids=ids, namespace=_namespace())
    vectors = getattr(response, "vectors", None) or {}
    return [
        _record_to_document(vec_id, getattr(vec, "metadata", None) or {})
        for vec_id, vec in vectors.items()
    ]


def get_indexed_sources() -> list[str]:
    """Return sorted filenames tracked in the library manifest."""
    return read_sources_manifest()


def delete_source(source_name: str) -> bool:
    """Delete all Pinecone vectors and the staged local file for *source_name*."""
    filename = os.path.basename(source_name)
    try:
        index = get_pinecone_index()
        index.delete(filter={"source": {"$eq": filename}}, namespace=_namespace())

        local_file = os.path.join(config.UPLOAD_DIR, filename)
        if os.path.isfile(local_file):
            os.remove(local_file)

        sources = set(read_sources_manifest())
        sources.discard(filename)
        _write_sources_manifest(sources)

        logger.info("[Pinecone] Deleted source '%s'", filename)
        return True
    except Exception as exc:
        logger.error("[Pinecone] delete_source failed for '%s': %s", filename, exc)
        return False


def clear_index() -> None:
    """Delete all vectors in the app's Pinecone namespace."""
    if not is_pinecone_configured():
        return
    index = get_pinecone_index()
    index.delete(delete_all=True, namespace=_namespace())
    _write_sources_manifest(set())
    logger.info("[Pinecone] Cleared namespace '%s'.", _namespace())
