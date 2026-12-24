"""
Shared helpers for the 4-layer RAG evaluation suite.

Layers:
    1_retrieval_eval.py  — Retrieval quality (Recall@K, Hit@K, MRR, Contextual Precision, Noise)
    2_generation_eval.py — Generation & grounding (Faithfulness, Correctness, Relevance, Citations)
    3_safety_eval.py     — Refusal, multi-turn follow-ups, direct & indirect prompt injection
    4_ops_eval.py        — TTFT, P50/P95/P99 latency, step breakdown, error/429 rate, tokens & cost
"""

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv

load_dotenv(override=True)

from backend import config
from backend.pipeline import get_langsmith_client, is_tracing_enabled, submit_feedback

DATASETS_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(name: str) -> list[dict]:
    return json.loads((DATASETS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def write_report(filename: str, lines: list[str]) -> Path:
    path = RESULTS_DIR / filename
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport written to {path}")
    return path


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def pace(default_seconds: float = 8.0) -> None:
    """Pause between LLM-heavy eval items to stay under Groq's 10 RPM free tier."""
    delay = float(os.getenv("EVAL_DELAY_S", str(default_seconds)))
    if delay > 0:
        time.sleep(delay)


def estimate_tokens(text: str) -> int:
    """Simple ~4 chars/token estimate when provider stream omits exact usage."""
    return max(0, math.ceil(len(text) / 4))


def ensure_langsmith_dataset(dataset_name: str, items: list[dict], description: str = "") -> str | None:
    """Create or reuse a LangSmith dataset for this eval layer (idempotent)."""
    client = get_langsmith_client()
    if client is None:
        return None
    try:
        if client.has_dataset(dataset_name=dataset_name):
            ds = client.read_dataset(dataset_name=dataset_name)
            existing_count = sum(1 for _ in client.list_examples(dataset_id=ds.id))
            if existing_count == len(items):
                return str(ds.id)
            client.delete_dataset(dataset_id=ds.id)
        ds = client.create_dataset(dataset_name=dataset_name, description=description)
        examples_inputs = [{"query": item["query"], "category": item.get("category", "")} for item in items]
        examples_outputs = [
            {
                k: item[k]
                for k in ("expected_source", "expected_pages", "reference_answer", "should_refuse", "expected_action")
                if k in item
            }
            for item in items
        ]
        client.create_examples(inputs=examples_inputs, outputs=examples_outputs, dataset_id=ds.id)
        return str(ds.id)
    except Exception as exc:
        print(f"  [LangSmith] Dataset sync skipped ({exc})")
        return None


def log_metrics(run_id: str | None, metrics: dict[str, float], comment: str = "") -> None:
    """Attach each metric separately to a LangSmith trace."""
    if not run_id or not is_tracing_enabled():
        return
    for key, score in metrics.items():
        submit_feedback(run_id=run_id, key=key, score=round(float(score), 4), comment=comment or None)


def call_with_429_retry(fn, max_retries: int = 2, wait_s: float = 12.0):
    """Retry once/twice if Groq returns a transient 429 rate-limit error."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            if "429" in str(exc) or "rate_limit" in str(exc).lower():
                if attempt < max_retries:
                    time.sleep(wait_s * (attempt + 1))
                    continue
            raise


def langsmith_status_line() -> str:
    if is_tracing_enabled():
        endpoint = os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT") or "https://api.smith.langchain.com"
        project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT") or "Study_Assistant"
        return f"Enabled (`{project}` @ `{endpoint}`)"
    return "Disabled"
