"""
Router accuracy & latency benchmark for the Personal Document & Study Assistant.

Tests all three strategies against a sample library of uploaded filenames
(including targeted_search, which the old empty-index benchmark never tested).

Usage:
    python eval/benchmark.py
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from backend import config
from backend.llm import get_llm
from backend.router import route_query

QUESTIONS_FILE = Path(__file__).parent / "sample_questions.json"
RESULTS_FILE = Path(__file__).parent / "results.md"
SAMPLE_SOURCES = ["resume.pdf", "study_guide.pdf", "notes.md"]


def run_benchmark() -> None:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    llm = get_llm(model_name=config.ROUTER_LLM_MODEL)
    print(f"Running {len(questions)} router queries on {config.ROUTER_LLM_MODEL}...\n")

    results = []
    correct = 0

    for q in questions:
        t = time.time()
        decision = route_query(q["question"], llm, SAMPLE_SOURCES)
        actual = decision["strategy"]
        latency = round(time.time() - t, 2)
        ok = actual == q["expected_strategy"]
        correct += int(ok)
        print(f"  [{q['id']:02d}/{len(questions)}] {'OK  ' if ok else 'FAIL'} {actual:<18} {latency:.2f}s  {q['question'][:50]}")
        results.append({**q, "actual": actual, "correct": ok, "latency_s": latency})

    accuracy = correct / max(1, len(questions)) * 100
    avg_latency = sum(r["latency_s"] for r in results) / max(1, len(results))
    print(f"\nAccuracy: {accuracy:.0f}% ({correct}/{len(questions)}) | Avg latency: {avg_latency:.2f}s")

    lines = [
        "# Benchmark Results — Study Assistant Router",
        "",
        f"> Model: `{config.ROUTER_LLM_MODEL}` | Sample sources: `{', '.join(SAMPLE_SOURCES)}`",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| **Routing Accuracy** | **{accuracy:.0f}%** ({correct}/{len(questions)}) |",
        f"| **Average Latency** | **{avg_latency:.2f}s** |",
        "",
        "| # | Category | Question | Expected | Actual | Result | Latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | `{r['category']}` | {r['question']} "
            f"| `{r['expected_strategy']}` | `{r['actual']}` | {'OK' if r['correct'] else 'FAIL'} | {r['latency_s']}s |"
        )
    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Written to {RESULTS_FILE}")


if __name__ == "__main__":
    run_benchmark()
