"""
Central configuration for the Agentic RAG system.

All tunable constants live here. Edit this file to change models, chunking,
retrieval thresholds, or cache settings without touching pipeline logic.
"""

import os

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_MODEL: str = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
ROUTER_LLM_MODEL: str = os.getenv("ROUTER_LLM_MODEL", LLM_MODEL)
LLM_TEMPERATURE: float = 0.1                  # Near-deterministic for routing + RAG
LLM_REQUEST_TIMEOUT: int = 30                 # Seconds before a Groq request times out
LLM_MAX_RETRIES: int = 2                      # Retry transient network errors

# ── Embedding & Reranker ──────────────────────────────────────────────────────
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"        # Local bi-encoder (no API key)
EMBEDDING_DIM: int = 384                         # Must match EMBEDDING_MODEL
RERANKER_MODEL: str = "BAAI/bge-reranker-large"  # Cross-encoder (GPU recommended)

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 800       # Characters per chunk
CHUNK_OVERLAP: int = 150    # Overlap across chunk boundaries

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K: int = 30                  # Candidates from dense MMR search
FETCH_K: int = 60                # Pool considered by MMR
MAX_RERANKED: int = 8            # Final chunks passed to the LLM
MAX_PARENTS: int = 5             # Parent docs expanded in hierarchical retrieval
MAX_EXPANDED_CHUNKS: int = 50    # Hard cap after parent expansion

# ── Hybrid Search (BM25 + Dense) ──────────────────────────────────────────────
ENABLE_HYBRID_SEARCH: bool = True
BM25_TOP_K: int = 30
RRF_K: int = 60
RRF_DENSE_WEIGHT: float = 0.7
RRF_BM25_WEIGHT: float = 0.3

# ── Answer Generation ─────────────────────────────────────────────────────────
CONTEXT_MAX_CHARS: int = 12_000
CHAT_HISTORY_WINDOW: int = 10

# ── Storage ───────────────────────────────────────────────────────────────────
QDRANT_PATH: str = "local_qdrant"
COLLECTION_NAME: str = "rag_collection"
UPLOAD_DIR: str = "uploaded_docs"
CLONED_REPOS_DIR: str = "cloned_repos"
MAX_FILE_SIZE_MB: int = 50

# ── Guardrail ─────────────────────────────────────────────────────────────────
GUARDRAIL_MAX_QUERY_LENGTH: int = 5000
GUARDRAIL_ENABLE_LLM_CHECK: bool = True

# ── Query Rewriting ───────────────────────────────────────────────────────────
RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.35  # Below this → rewrite + retry
MAX_RETRIEVAL_ATTEMPTS: int = 1               # Rewrite at most once

# ── Redis Cache ───────────────────────────────────────────────────────────────
REDIS_URL: str = os.getenv("REDIS_URL", "redis://localhost:6379")
CACHE_TTL_SECONDS: int = 6 * 3600  # 6 hours
CACHE_ENABLED: bool = os.getenv("CACHE_ENABLED", "true").lower() in {"1", "true", "yes"}
REDIS_RETRY_COOLDOWN_SECONDS: int = 60  # Retry Redis after a transient outage
