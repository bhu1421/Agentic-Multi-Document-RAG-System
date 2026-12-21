# Retrieval Benchmark — Dense vs Dense + Reranker

> Embeddings: `all-MiniLM-L6-v2` | Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` | Queries: 12

| Method | Hit@1 | Hit@3 | Hit@5 | MRR | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `dense` | 100.0% | 100.0% | 100.0% | 1.000 | 10 ms |
| `dense_rerank` | 91.7% | 100.0% | 100.0% | 0.958 | 71 ms |
