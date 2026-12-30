"""
Layer 4 Evaluation — Operational / System Metrics (Streaming TTFT, Latency, Errors, Cost).

Tracks:
- TTFT (Time to First Token): Wall time until the first streamed token arrives.
- P50 / P95 / P99 End-to-End Latency: Successful runs only, broken down by step.
- Error / Timeout / 429 Rate: Tracked SEPARATELY so failed requests never fake a speedup.
- Estimated Token Usage & Cost per Query (configure INPUT_COST_PER_1M / OUTPUT_COST_PER_1M).

Usage:
    python eval/4_ops_eval.py
"""

import os
import time

from common import (
    ensure_langsmith_dataset,
    estimate_tokens,
    langsmith_status_line,
    load_dataset,
    log_metrics,
    mean,
    percentile,
    pace,
    write_report,
)

from backend import config
from backend.pipeline import stream_answer

INPUT_COST_PER_1M = float(os.getenv("INPUT_COST_PER_1M", "0.075"))
OUTPUT_COST_PER_1M = float(os.getenv("OUTPUT_COST_PER_1M", "0.30"))


def main() -> None:
    items = load_dataset("ops")
    ds_id = ensure_langsmith_dataset(
        "study-eval-ops",
        items,
        description="Layer 4 latency, TTFT, error rate, and token cost eval.",
    )
    print(f"Layer 4 — Ops Eval | {len(items)} representative queries | dataset_id={ds_id or 'local'}\n")

    rows = []
    ok_latencies = []
    ok_ttfts = []
    errors = 0
    step_totals: dict[str, list[float]] = {}

    for item in items:
        t0 = time.time()
        ttft = None
        answer = ""
        meta = {}
        had_error = False

        try:
            for kind, payload in stream_answer(query=item["query"], chat_history=[], enable_reranker=True, enable_web_search=False):
                if kind == "token" and ttft is None:
                    ttft = time.time() - t0
                elif kind == "answer":
                    answer = payload
                elif kind == "meta":
                    meta = payload
                elif kind == "error":
                    had_error = True
        except Exception:
            had_error = True

        total_s = time.time() - t0
        if had_error or not answer:
            errors += 1
            rows.append({**item, "error": True, "total_s": total_s, "ttft_s": None, "in_tok": 0, "out_tok": 0, "cost": 0.0, "timings": {}})
            print(f"  [{item['id']:02d}/{len(items)}] ERROR  {total_s:.2f}s  {item['complexity']:<8} {item['query'][:42]}")
            pace(10.0)
            continue

        docs = meta.get("docs") or []
        context_chars = sum(len(d.page_content) for d in docs)
        in_tok = estimate_tokens(item["query"]) + estimate_tokens("x" * context_chars) + 250  # prompt overhead est.
        out_tok = estimate_tokens(answer)
        cost = (in_tok / 1_000_000) * INPUT_COST_PER_1M + (out_tok / 1_000_000) * OUTPUT_COST_PER_1M

        ttft_val = ttft if ttft is not None else total_s
        ok_latencies.append(total_s)
        ok_ttfts.append(ttft_val)

        timings = meta.get("timings") or {}
        for step, sec in timings.items():
            step_totals.setdefault(step, []).append(float(sec))

        log_metrics(
            meta.get("run_id"),
            {"ttft_s": ttft_val, "est_cost_usd": cost, "total_tokens_est": in_tok + out_tok},
            comment=f"complexity={item['complexity']}",
        )
        print(
            f"  [{item['id']:02d}/{len(items)}] OK  {item['complexity']:<8} TTFT={ttft_val:.2f}s  "
            f"Total={total_s:.2f}s  ~{in_tok + out_tok} tok  ${cost:.5f}"
        )
        rows.append({
            **item,
            "error": False,
            "total_s": total_s,
            "ttft_s": ttft_val,
            "in_tok": in_tok,
            "out_tok": out_tok,
            "cost": cost,
            "timings": timings,
        })
        pace(10.0)

    valid = [r for r in rows if not r["error"]]
    avg_cost = mean([r["cost"] for r in valid])
    avg_tok = mean([r["in_tok"] + r["out_tok"] for r in valid])

    lines = [
        "# Layer 4 — Operational / System Metrics",
        "",
        f"> Model: `{config.LLM_MODEL}` | LangSmith: {langsmith_status_line()} | Cost assumption (env-configurable): `${INPUT_COST_PER_1M}/1M in`, `${OUTPUT_COST_PER_1M}/1M out`",
        "",
        "## Summary (successful runs only; errors tracked separately)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| **TTFT (Mean / P50 / P95)** | **{mean(ok_ttfts):.2f}s / {percentile(ok_ttfts, 0.50):.2f}s / {percentile(ok_ttfts, 0.95):.2f}s** |",
        f"| **End-to-End (P50 / P95 / P99)** | **{percentile(ok_latencies, 0.50):.2f}s / {percentile(ok_latencies, 0.95):.2f}s / {percentile(ok_latencies, 0.99):.2f}s** |",
        f"| **Error / Timeout / 429 Rate** | **{errors}/{len(rows)} ({errors / max(1, len(rows)) * 100:.1f}%)** |",
        f"| **Avg Tokens / Query (est.)** | **~{avg_tok:.0f} tokens** |",
        f"| **Avg Cost / Query (est.)** | **${avg_cost:.5f}** (${avg_cost * 1000:.3f} / 1k queries) |",
        "",
        "## Per-Step Latency Breakdown (mean)",
        "",
        "| Step | Mean Latency |",
        "|---|---:|",
    ]
    for step, vals in step_totals.items():
        lines.append(f"| `{step}` | {mean(vals):.2f}s |")

    lines += [
        "",
        "## Per-Query Breakdown",
        "",
        "| # | Complexity | Status | TTFT | Total | In/Out Tok (est.) | Cost (est.) | Query |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ttft_s = "-" if r["ttft_s"] is None else f"{r['ttft_s']:.2f}s"
        lines.append(
            f"| {r['id']} | `{r['complexity']}` | {'ERROR' if r['error'] else 'OK'} | {ttft_s} "
            f"| {r['total_s']:.2f}s | {r['in_tok']}/{r['out_tok']} | ${r['cost']:.5f} | {r['query'][:45]} |"
        )

    write_report("4_ops.md", lines)


if __name__ == "__main__":
    main()
