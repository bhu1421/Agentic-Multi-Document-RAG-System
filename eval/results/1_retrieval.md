# Layer 1 — Retrieval Evaluation (`LLM EvalS.pdf`, 98 pages)

> Index: `study-assistant` | Embeddings: `all-MiniLM-L6-v2` | Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` | LangSmith: Enabled (`Study_Assistant` @ `https://aws.api.smith.langchain.com`)

## Aggregate Metrics

| Metric | Value | Meaning |
|---|---:|---|
| **Hit@1** | **90.0%** | Right page (±1) ranked #1 |
| **Hit@3** | **96.7%** | Right page (±1) in top 3 |
| **Recall@6** | **96.7%** | Right page (±1) in top 6 sent to LLM |
| **MRR** | **0.933** | Mean reciprocal rank of first hit |
| **Contextual Precision** | **0.906** | Rank-aware precision (rewards early hits) |
| **Context Relevance** | **69.7%** | Useful chunks in top 6 |
| **Context Noise** | **30.3%** | Distracting chunks in top 6 |
| **Latency (P50 / P95)** | **1637 ms / 2214 ms** | Pinecone + neighbor fetch + rerank |

## Per-Query Breakdown

| # | Category | Hit@1 | Hit@3 | R@6 | MRR | CP | Noise | Latency | Question |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `fact` | 0 | 1 | 1 | 0.50 | 0.50 | 50% | 8017ms | How many practical engineering questions does an LLM Ev |
| 2 | `concept` | 1 | 1 | 1 | 1.00 | 0.75 | 50% | 1533ms | Why is an LLM Eval described as NOT just a metric? |
| 3 | `table` | 1 | 1 | 1 | 1.00 | 1.00 | 50% | 1493ms | In the Model Evals vs Application Evals table, what is  |
| 4 | `table` | 1 | 1 | 1 | 1.00 | 0.83 | 33% | 1769ms | Which benchmark is listed for Long Context Handling and |
| 5 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1637ms | In the Zomato example mentioned in the document, what s |
| 6 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 75% | 1637ms | What is the Retriever Recall@K example in the CampusX R |
| 7 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 50% | 1799ms | How many student answers are collected for the SME gold |
| 8 | `casual` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1532ms | what tools send alerts when online latency spikes durin |
| 9 | `concept` | 0 | 0 | 0 | 0.00 | 0.00 | 100% | 1699ms | Why do math evals reveal accuracy clearly compared to o |
| 10 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1489ms | What does verifiable constraint satisfaction test in in |
| 11 | `analogy` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1484ms | Explain the exam paper vs exam administration analogy f |
| 12 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1565ms | Name two standard eval harnesses mentioned alongside El |
| 13 | `concept` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1509ms | Why are self-reported frontier lab benchmark scores com |
| 14 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1836ms | What percentage of label errors did expert audits find  |
| 15 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 50% | 2214ms | In AGIEval, how many exam sections and total questions  |
| 16 | `definition` | 1 | 1 | 1 | 1.00 | 1.00 | 75% | 1554ms | How does the guide define an LLM leaderboard? |
| 17 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1810ms | What are the two SQLite tables and input token count in |
| 18 | `fact` | 1 | 1 | 1 | 1.00 | 0.83 | 50% | 1827ms | Why did the custom model eval pick Claude Sonnet 5 over |
| 19 | `casual` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1725ms | how did Kimi K3 actually perform vs hype? |
| 20 | `concept` | 1 | 1 | 1 | 1.00 | 1.00 | 75% | 1659ms | What sampling strategy is recommended to control cost d |
| 21 | `formula` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1652ms | How does Contextual Precision contrast Case A and Case  |
| 22 | `structure` | 0 | 1 | 1 | 0.50 | 0.50 | 50% | 1449ms | What are the three levels of the RAG Eval Suite? |
| 23 | `code` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1921ms | In DeepEval GEval, what does strict_mode=True enforce a |
| 24 | `table` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1530ms | What is the difference between non-adversarial and adve |
| 25 | `table` | 1 | 1 | 1 | 1.00 | 1.00 | 25% | 1837ms | In the eval_latency.py live demo results table, what we |
| 26 | `concept` | 1 | 1 | 1 | 1.00 | 1.00 | 0% | 1641ms | Why should latency never be inspected without tracking  |
| 27 | `casual` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 1511ms | how many repeat runs give reliable API averages? |
| 28 | `concept` | 1 | 1 | 1 | 1.00 | 0.92 | 25% | 1379ms | Why must regression checks know the direction of each m |
| 29 | `concept` | 1 | 1 | 1 | 1.00 | 1.00 | 50% | 1599ms | Should all LLM evaluation metrics be combined into one  |
| 30 | `fact` | 1 | 1 | 1 | 1.00 | 0.83 | 33% | 1502ms | What dashboard name and Slack alert thresholds were con |
