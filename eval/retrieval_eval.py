"""
Offline retrieval benchmark: Dense cosine vs Dense + Fast CPU Reranker.

Runs completely in memory with zero network calls to Pinecone so you can
benchmark embeddings and reranking cleanly before uploading documents.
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
sys.path.insert(0, str(Path(__file__).parent.parent))

from langchain_core.documents import Document

from backend import config
from backend.chunker import chunk_documents
from backend.retrieval import get_reranker
from backend.vectordb import get_embeddings

DATASET_FILE = Path(__file__).parent / "retrieval_dataset.json"
OUTPUT_FILE = Path(__file__).parent / "retrieval_results.md"


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _compute_metrics(ranks: list[int | None]) -> dict[str, float]:
    n = max(1, len(ranks))
    return {
        "hit@1": sum(1 for r in ranks if r is not None and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r is not None and r <= 3) / n,
        "hit@5": sum(1 for r in ranks if r is not None and r <= 5) / n,
        "mrr": sum(1.0 / r for r in ranks if r is not None) / n,
    }


def _find_rank(docs: list[Document], expected_source: str) -> int | None:
    for idx, doc in enumerate(docs, start=1):
        if doc.metadata.get("source") == expected_source:
            return idx
    return None


def main() -> None:
    data = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
    raw_docs = [
        Document(page_content=item["text"], metadata={"source": item["source"]})
        for item in data["documents"]
    ]
    chunks = chunk_documents(raw_docs)

    embeddings = get_embeddings()
    reranker = get_reranker()
    chunk_vectors = embeddings.embed_documents([c.page_content for c in chunks])

    ranks = {"dense": [], "dense_rerank": []}
    timings = {"dense": [], "dense_rerank": []}

    for item in data["queries"]:
        query = item["query"]
        expected = item["expected_source"]

        t0 = time.time()
        q_vec = embeddings.embed_query(query)
        dense_docs = [
            doc
            for doc, _ in sorted(
                ((doc, _cosine(q_vec, vec)) for doc, vec in zip(chunks, chunk_vectors)),
                key=lambda pair: pair[1],
                reverse=True,
            )
        ]
        t_dense = time.time() - t0

        t1 = time.time()
        scores = reranker.score([[query, doc.page_content] for doc in dense_docs])
        reranked_docs = [doc for doc, _ in sorted(zip(dense_docs, scores), key=lambda p: p[1], reverse=True)]
        t_rerank = t_dense + (time.time() - t1)

        ranks["dense"].append(_find_rank(dense_docs, expected))
        ranks["dense_rerank"].append(_find_rank(reranked_docs, expected))
        timings["dense"].append(t_dense)
        timings["dense_rerank"].append(t_rerank)

    lines = [
        "# Retrieval Benchmark — Dense vs Dense + Reranker",
        "",
        f"> Embeddings: `{config.EMBEDDING_MODEL}` | Reranker: `{config.RERANKER_MODEL}` | Queries: {len(data['queries'])}",
        "",
        "| Method | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for method in ("dense", "dense_rerank"):
        m = _compute_metrics(ranks[method])
        avg_ms = (sum(timings[method]) / max(1, len(timings[method]))) * 1000
        lines.append(
            f"| `{method}` | {m['hit@1']*100:.1f}% | {m['hit@3']*100:.1f}% "
            f"| {m['hit@5']*100:.1f}% | {m['mrr']:.3f} | {avg_ms:.0f} ms |"
        )
        print(
            f"{method:<14} Hit@1={m['hit@1']*100:5.1f}%  Hit@3={m['hit@3']*100:5.1f}%  "
            f"Hit@5={m['hit@5']*100:5.1f}%  MRR={m['mrr']:.3f}  avg={avg_ms:.0f}ms"
        )

    OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
