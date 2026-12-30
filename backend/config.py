"""
Central settings, logging, compute-device detection, and Groq LLM factory.
"""

import functools
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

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

# ── Chunking & Multimodal PDF Ingestion ───────────────────────────────────────
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150
VISION_MODEL: str = os.getenv("VISION_MODEL", "")              # Auto: gemini-2.5-flash or gpt-4o-mini
VISION_BASE_URL: str = os.getenv("VISION_BASE_URL", "https://api.openai.com/v1")
VISION_MIN_TEXT_CHARS: int = 100                               # Low-text pages trigger captioning
VISION_RENDER_DPI: int = 150                                   # PNG render resolution for diagrams
VISION_MAX_PAGES_PER_PDF: int = 20                             # Guard against huge scanned PDFs
VISION_TIMEOUT_SECONDS: int = 45

# ── Retrieval & Optional Web Search Fallback ──────────────────────────────────
TOP_K: int = 15                # Candidate chunks queried from Pinecone
MAX_RERANKED: int = 4          # Final grounded chunks passed to the LLM (tuned via eval)
MIN_CHUNK_SCORE: float = 0.35  # Drop reranked noise below this sigmoid score (always keep top 1)
MAX_PARENTS: int = 5           # Max documents/pages expanded around matched chunks
MAX_EXPANDED_CHUNKS: int = 30  # Cap after neighbor expansion before reranking
NEIGHBOR_WINDOW: int = 1       # Neighbor chunks fetched on each side of a match
DEFAULT_ENABLE_WEB_SEARCH: bool = True   # Falls back to Tavily when missing from docs or general knowledge
TAVILY_MAX_RESULTS: int = 4
TAVILY_TIMEOUT_SECONDS: int = 15

# ── Answer Generation & Study Modes ───────────────────────────────────────────
CONTEXT_MAX_CHARS: int = 12_000
CHAT_HISTORY_WINDOW: int = 8
DEFAULT_STUDY_MODE: str = "Q&A"
STUDY_MODES: dict[str, str] = {
    "Q&A": "Answer the user's question directly and accurately.",
    "Explain Simply": (
        "Explain the concept in clear, plain language suitable for a student. "
        "Use short paragraphs, bullet points, and a simple analogy if helpful — "
        "without inventing facts outside the passages."
    ),
    "Quiz Me": (
        "Create 3–5 practice questions based strictly on the passages "
        "(mix of conceptual and detail questions). Put the correct answers with inline citations "
        "in a separate **Answers** section at the bottom."
    ),
    "Summary": (
        "Write a concise, structured bullet-point summary highlighting the key takeaways, "
        "definitions, numbers, and table facts from the passages."
    ),
}

# ── Pinecone Vector Database ──────────────────────────────────────────────────
PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "study-assistant")
PINECONE_CLOUD: str = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION: str = os.getenv("PINECONE_REGION", "us-east-1")
PINECONE_UPSERT_BATCH_SIZE: int = 100

# ── Local File Staging ────────────────────────────────────────────────────────
UPLOAD_DIR: str = "uploaded_docs"
SOURCES_MANIFEST_PATH: str = os.path.join(UPLOAD_DIR, ".sources.json")
MAX_FILE_SIZE_MB: int = 50

# ── Input Validation ──────────────────────────────────────────────────────────
MAX_QUERY_LENGTH: int = 5000

# ── Query Rewriting & Refusal ─────────────────────────────────────────────────
RETRIEVAL_CONFIDENCE_THRESHOLD: float = 0.35  # Below this → rewrite & retry once
RETRIEVAL_REFUSAL_THRESHOLD: float = 0.05     # Tuned on real-PDF eval: unanswerables scored 0.00–0.03
MAX_RETRIEVAL_ATTEMPTS: int = 1


# ── Shared Helpers ────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """Return a module-level stdout logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)-24s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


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


@functools.lru_cache(maxsize=4)
def get_llm(
    model_name: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE,
):
    """Return a cached Groq chat model instance."""
    from langchain_groq import ChatGroq

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")

    return ChatGroq(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        request_timeout=LLM_REQUEST_TIMEOUT,
        max_retries=LLM_MAX_RETRIES,
    )
