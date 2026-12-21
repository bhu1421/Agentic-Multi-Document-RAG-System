"""
Optional Redis response cache for the Agentic RAG pipeline.

Safety rules:
- Cache key includes user_id, corpus_version, recent chat history hash, and normalised query.
- Web search responses (live/time-sensitive data) are never cached.
- If Redis is unreachable, retry after a cooldown instead of disabling caching permanently.
"""

import hashlib
import json
import time
from datetime import datetime

from backend import config
from backend.logger import get_logger

logger = get_logger(__name__)

_redis_client = None
_last_failure_at: float | None = None

_UNCACHEABLE_SOURCE_TYPES = {"web", "hybrid_web"}


def get_redis_client():
    """Return a connected Redis client, or None if disabled/unavailable."""
    global _redis_client, _last_failure_at

    if not config.CACHE_ENABLED:
        return None

    if _redis_client is not None:
        return _redis_client

    if _last_failure_at is not None and (time.time() - _last_failure_at) < config.REDIS_RETRY_COOLDOWN_SECONDS:
        return None

    try:
        import redis

        client = redis.Redis.from_url(
            config.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        _redis_client = client
        _last_failure_at = None
        logger.info("[Cache] Redis connected: %s", config.REDIS_URL)
        return _redis_client
    except Exception as exc:
        _last_failure_at = time.time()
        logger.warning("[Cache] Redis unavailable (%s) — retrying in %ds", exc, config.REDIS_RETRY_COOLDOWN_SECONDS)
        return None


def reset_redis_client() -> None:
    """Clear the cached Redis client and failure cooldown."""
    global _redis_client, _last_failure_at
    _redis_client = None
    _last_failure_at = None


def _history_digest(chat_history: list | None) -> str:
    """Hash the last 4 messages so follow-up questions never collide in cache."""
    if not chat_history:
        return "nohist"
    recent = chat_history[-4:]
    raw = json.dumps(
        [{"role": m.get("role", ""), "content": m.get("content", "")} for m in recent],
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def build_cache_key(
    user_id: str,
    query: str,
    corpus_version: str = "",
    chat_history: list | None = None,
    model_name: str | None = None,
) -> str:
    """Build a deterministic cache key scoped to user, model, corpus version, and recent history."""
    normalised = " ".join(query.strip().lower().split())
    hist_hash = _history_digest(chat_history)
    model = model_name if model_name is not None else config.LLM_MODEL
    raw = f"{user_id}:{model}:{corpus_version}:{hist_hash}:{normalised}"
    return f"rag:cache:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


def _current_corpus_version() -> str:
    try:
        from backend.vectordb import get_corpus_version
        return get_corpus_version()
    except Exception:
        return ""


def cache_check_node(state: dict) -> dict:
    """LangGraph node: check Redis for a valid cached response."""
    t = time.time()
    client = get_redis_client()
    if client is None:
        return {
            "cache_hit": False,
            "timings": {**state.get("timings", {}), "cache_check": round(time.time() - t, 2)},
        }

    key = build_cache_key(
        user_id=state.get("user_id", "public"),
        query=state.get("query", ""),
        corpus_version=_current_corpus_version(),
        chat_history=state.get("chat_history"),
    )

    try:
        cached = client.get(key)
        if cached:
            data = json.loads(cached)
            logger.info("[Cache] HIT key=%s", key[:24])
            return {
                "cache_hit": True,
                "answer": data["answer"],
                "source_type": data.get("source_type", "cached"),
                "timings": {**state.get("timings", {}), "cache_check": round(time.time() - t, 2)},
            }
    except Exception as exc:
        logger.warning("[Cache] Read failed: %s", exc)
        reset_redis_client()

    return {
        "cache_hit": False,
        "timings": {**state.get("timings", {}), "cache_check": round(time.time() - t, 2)},
    }


def cache_store_node(state: dict) -> dict:
    """LangGraph node: store eligible answers in Redis."""
    t = time.time()
    client = get_redis_client()
    timings = {**state.get("timings", {}), "cache_store": round(time.time() - t, 2)}

    if client is None or state.get("cache_hit") or state.get("guardrail_result") == "blocked":
        return {"timings": timings}

    source_type = state.get("source_type", "")
    if source_type in _UNCACHEABLE_SOURCE_TYPES:
        return {"timings": timings}

    answer = state.get("answer", "")
    if not answer or answer == "I couldn't generate an answer.":
        return {"timings": timings}

    key = build_cache_key(
        user_id=state.get("user_id", "public"),
        query=state.get("query", ""),
        corpus_version=_current_corpus_version(),
        chat_history=state.get("chat_history"),
    )
    payload = json.dumps({
        "answer": answer,
        "source_type": source_type,
        "timestamp": datetime.now().isoformat(),
    })

    try:
        client.setex(key, config.CACHE_TTL_SECONDS, payload)
        logger.info("[Cache] STORED key=%s ttl=%ds", key[:24], config.CACHE_TTL_SECONDS)
    except Exception as exc:
        logger.warning("[Cache] Write failed: %s", exc)
        reset_redis_client()

    return {"timings": timings}


def route_after_cache(state: dict) -> str:
    """Short-circuit straight to END on cache hit."""
    return "__end__" if state.get("cache_hit") else "guardrail"
