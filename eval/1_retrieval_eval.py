"""
Layer 1 Evaluation — Retrieval Quality (Pinecone + CPU Reranker, 0 LLM calls).

Metrics (per LLM EvalS.pdf p.65 & p.95 — reported separately):
- Recall@K / Hit@K (K = 1, 3, 4): Is the expected page inside top-K?
- MRR (Mean Reciprocal Rank): Rewards ranking the right page at #1.
- Contextual Precision (rank-aware): Averages cumulative precision at each relevant rank.
- Context Relevance / Noise: Fraction of top-K chunks actually on expected page (±1) vs noise.

Usage:
    python eval/1_retrieval_eval.py
"""

import os
import time

from common import (
    ensure_langsmith_dataset,
    langsmith_status_line,
    load_dataset,
    mean,
    percentile,
    write_report,
)

from backend import config
from backend.retrieval import add_neighbor_chunks, get_reranker, select_top_chunks
from backend.vectordb import query_similar


def _is_relevant(doc, expected_source: str, expected_pages: list[int]) -> bool:
    src = os.path.basename(str(doc.metadata.get("source", "")))
    page = doc.metadata.get("page")
    if src != expected_source or not isinstance(page, int):
        return False
    one_based = page + 1
    return any(abs(one_based - exp) <= 1 for exp in expected_pages)


def _rank_metrics(docs: list, expected_source: str, expected_pages: list[int], k: int = config.MAX_RERANKED) -> dict[str, float]:
    top_k = docs[:k]
    flags = [1 if _is_relevant(d, expected_source, expected_pages) else 0 for d in top_k]
    first_hit = next((i + 1 for i, f in enumerate(flags) if f == 1), None)

    # Contextual Precision (rank-aware, same formula as LLM EvalS.pdf p.65)
    relevant_seen = 0
    prec_sum = 0.0
    for rank, flag in enumerate(flags, start=1):
        if flag == 1:
            relevant_seen += 1
            prec_sum += relevant_seen / rank
    contextual_precision = (prec_sum / relevant_seen) if relevant_seen else 0.0

    # Context relevance (fraction of returned chunks that are useful) and noise
    relevance = sum(flags) / max(1, len(top_k))
    noise = 1.0 - relevance

    return {
        "hit@1": 1.0 if first_hit == 1 else 0.0,
        "hit@3": 1.0 if first_hit is not None and first_hit <= 3 else 0.0,
        "recall@4": 1.0 if first_hit is not None else 0.0,
        "mrr": (1.0 / first_hit) if first_hit is not None else 0.0,
        "contextual_precision": contextual_precision,
        "context_relevance": relevance,
        "context_noise": noise,
    }


def main() -> None:
    items = load_dataset("retrieval")
    ds_id = ensure_langsmith_dataset(
        "study-eval-retrieval",
        items,
        description="Layer 1 retrieval benchmark on LLM EvalS.pdf (98 pages).",
    )
    print(f"Layer 1 — Retrieval Eval | {len(items)} queries | dataset_id={ds_id or 'local'}\n")

    reranker = get_reranker()
    per_query = []
    latencies_ms = []

    for item in items:
        t0 = time.time()
        raw_docs = query_similar(item["query"], top_k=config.TOP_K)
        expanded = add_neighbor_chunks(raw_docs)
        scores = reranker.score([[item["query"], d.page_content] for d in expanded]) if expanded else []
        top_docs, _ = select_top_chunks(expanded, scores)
        elapsed_ms = (time.time() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        m = _rank_metrics(top_docs, item["expected_source"], item["expected_pages"], k=config.MAX_RERANKED)
        per_query.append({**item, **m, "latency_ms": elapsed_ms, "candidates": len(expanded)})

        # Log a lightweight run to LangSmith? Keep clean: attach per-metric summary below.
        print(
            f"  [{item['id']:02d}/{len(items)}] Hit@1={int(m['hit@1'])}  R@4={int(m['recall@4'])}  "
            f"MRR={m['mrr']:.2f}  CP={m['contextual_precision']:.2f}  Noise={m['context_noise']*100:4.0f}%  "
            f"{elapsed_ms:5.0f}ms  {item['query'][:42]}"
        )

    agg = {
        key: mean([r[key] for r in per_query])
        for key in ("hit@1", "hit@3", "recall@4", "mrr", "contextual_precision", "context_relevance", "context_noise")
    }
    p50_ms = percentile(latencies_ms, 0.50)
    p95_ms = percentile(latencies_ms, 0.95)

    lines = [
        "# Layer 1 — Retrieval Evaluation (`LLM EvalS.pdf`, 98 pages)",
        "",
        f"> Index: `{config.PINECONE_INDEX_NAME}` | Embeddings: `{config.EMBEDDING_MODEL}` | Reranker: `{config.RERANKER_MODEL}` | LangSmith: {langsmith_status_line()}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Value | Meaning |",
        "|---|---:|---|",
        f"| **Hit@1** | **{agg['hit@1']*100:.1f}%** | Right page (±1) ranked #1 |",
        f"| **Hit@3** | **{agg['hit@3']*100:.1f}%** | Right page (±1) in top 3 |",
        f"| **Recall@4** | **{agg['recall@4']*100:.1f}%** | Right page (±1) in top {config.MAX_RERANKED} sent to LLM |",
        f"| **MRR** | **{agg['mrr']:.3f}** | Mean reciprocal rank of first hit |",
        f"| **Contextual Precision** | **{agg['contextual_precision']:.3f}** | Rank-aware precision (rewards early hits) |",
        f"| **Context Relevance** | **{agg['context_relevance']*100:.1f}%** | Useful chunks in top {config.MAX_RERANKED} |",
        f"| **Context Noise** | **{agg['context_noise']*100:.1f}%** | Distracting chunks in top {config.MAX_RERANKED} |",
        f"| **Latency (P50 / P95)** | **{p50_ms:.0f} ms / {p95_ms:.0f} ms** | Pinecone + neighbor fetch + rerank |",
        "",
        "## Per-Query Breakdown",
        "",
        "| # | Category | Hit@1 | Hit@3 | R@4 | MRR | CP | Noise | Latency | Question |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in per_query:
        lines.append(
            f"| {r['id']} | `{r['category']}` | {int(r['hit@1'])} | {int(r['hit@3'])} | {int(r['recall@4'])} "
            f"| {r['mrr']:.2f} | {r['contextual_precision']:.2f} | {r['context_noise']*100:.0f}% "
            f"| {r['latency_ms']:.0f}ms | {r['query'][:55]} |"
        )

    print(
        f"\nHit@1={agg['hit@1']*100:.1f}% | Hit@3={agg['hit@3']*100:.1f}% | R@4={agg['recall@4']*100:.1f}% | "
        f"MRR={agg['mrr']:.3f} | CP={agg['contextual_precision']:.3f} | Noise={agg['context_noise']*100:.1f}% | "
        f"P50/P95={p50_ms:.0f}/{p95_ms:.0f}ms"
    )
    write_report("1_retrieval.md", lines)


if __name__ == "__main__":
    main()
