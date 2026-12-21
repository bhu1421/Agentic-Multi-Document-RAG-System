"""
Central configuration for the Personal Document & Study Assistant.
"""

import os

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
ROUTER_LLM_MODEL: str = os.getenv("ROUTER_LLM_MODEL", LLM_MODEL)
LLM_TEMPERATURE: float = 0.1
LLM_REQUEST_TIMEOUT: int = 30
LLM_MAX_RETRIES: int = 2

# ── Embedding & Lightweight CPU Reranker ──────────────────────────────────────
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"                     # 384-dim vectors
EMBEDDING_DIM: int = 384
RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # Fast ~80MB CPU cross-encoder
DEFAULT_ENABLE_RERANKER: bool = True

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K: int = 15                # Candidate chunks queried from Pinecone
MAX_RERANKED: int = 6          # Final grounded chunks passed to the LLM
MAX_PARENTS: int = 5           # Max documents/pages expanded around matched chunks
MAX_EXPANDED_CHUNKS: int = 30  # Cap after neighbor expansion before reranking
NEIGHBOR_WINDOW: int = 1       # Neighbor chunks fetched on each side of a match

# ── Answer Generation ─────────────────────────────────────────────────────────
CONTEXT_MAX_CHARS: int = 12_000
CHAT_HISTORY_WINDOW: int = 8

# ── Pinecone Vector Database ──────────────────────────────────────────────────
PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "study-assistant")
PINECONE_CLOUD: str = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION: str = os.getenv("PINECONE_REGION", "us-east-1")
PINECONE_NAMESPACE: str = os.getenv("PINECONE_NAMESPACE", "library")
PINECONE_UPSERT_BATCH_SIZE: int = 100

# ── Local File Staging ────────────────────────────────────────────────────────
UPLOAD_DIR: str = "uploaded_docs"
SOURCES_MANIFEST_PATH: str = os.path.join(UPLOAD_DIR, ".sources.json")
MAX_FILE_SIZE_MB: int = 50

# ── Guardrail (deterministic checks only — zero extra LLM calls) ──────────────
GUARDRAIL_MAX_QUERY_LENGTH: int = 5000

# ── Query Rewriting ───────────────────────────────────────────────────────────
RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.35
MAX_RETRIEVAL_ATTEMPTS: int = 1
