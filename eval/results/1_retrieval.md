# Layer 1 — Retrieval Evaluation (`LLM EvalS.pdf`, 98 pages)

> Index: `study-assistant` | Embeddings: `all-MiniLM-L6-v2` | Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` | LangSmith: Enabled (`Study_Assistant` @ `https://aws.api.smith.langchain.com`)

## Aggregate Metrics

| Metric | Value | Meaning |
|---|---:|---|
| **Hit@1** | **90.0%** | Right page (±1) ranked #1 |
| **Hit@3** | **96.7%** | Right page (±1) in top 3 |
| **Recall@6** | **100.0%** | Right page (±1) in top 6 sent to LLM |
| **MRR** | **0.942** | Mean reciprocal rank of first hit |
| **Contextual Precision** | **0.844** | Rank-aware precision (rewards early hits) |
| **Context Relevance** | **39.4%** | Useful chunks in top 6 |
| **Context Noise** | **60.6%** | Distracting chunks in top 6 |
| **Latency (P50 / P95)** | **837 ms / 1099 ms** | Pinecone + neighbor fetch + rerank |

## Per-Query Breakdown

| # | Category | Hit@1 | Hit@3 | R@6 | MRR | CP | Noise | Latency | Question |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `fact` | 0 | 1 | 1 | 0.50 | 0.50 | 50% | 7055ms | How many practical engineering questions does an LLM Ev |
| 2 | `concept` | 1 | 1 | 1 | 1.00 | 0.70 | 50% | 808ms | Why is an LLM Eval described as NOT just a metric? |
| 3 | `table` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 787ms | In the Model Evals vs Application Evals table, what is  |
| 4 | `table` | 1 | 1 | 1 | 1.00 | 0.83 | 67% | 1099ms | Which benchmark is listed for Long Context Handling and |
| 5 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 830ms | In the Zomato example mentioned in the document, what s |
| 6 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 83% | 799ms | What is the Retriever Recall@K example in the CampusX R |
| 7 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 849ms | How many student answers are collected for the SME gold |
| 8 | `casual` | 1 | 1 | 1 | 1.00 | 1.00 | 83% | 788ms | what tools send alerts when online latency spikes durin |
| 9 | `concept` | 0 | 0 | 1 | 0.25 | 0.25 | 83% | 922ms | Why do math evals reveal accuracy clearly compared to o |
| 10 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 760ms | What does verifiable constraint satisfaction test in in |
| 11 | `analogy` | 1 | 1 | 1 | 1.00 | 1.00 | 83% | 771ms | Explain the exam paper vs exam administration analogy f |
| 12 | `fact` | 1 | 1 | 1 | 1.00 | 0.75 | 67% | 847ms | Name two standard eval harnesses mentioned alongside El |
| 13 | `concept` | 1 | 1 | 1 | 1.00 | 1.00 | 83% | 829ms | Why are self-reported frontier lab benchmark scores com |
| 14 | `fact` | 1 | 1 | 1 | 1.00 | 0.93 | 17% | 919ms | What percentage of label errors did expert audits find  |
| 15 | `fact` | 1 | 1 | 1 | 1.00 | 0.81 | 17% | 992ms | In AGIEval, how many exam sections and total questions  |
| 16 | `definition` | 1 | 1 | 1 | 1.00 | 0.63 | 50% | 918ms | How does the guide define an LLM leaderboard? |
| 17 | `fact` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 895ms | What are the two SQLite tables and input token count in |
| 18 | `fact` | 1 | 1 | 1 | 1.00 | 0.83 | 67% | 972ms | Why did the custom model eval pick Claude Sonnet 5 over |
| 19 | `casual` | 1 | 1 | 1 | 1.00 | 0.72 | 50% | 903ms | how did Kimi K3 actually perform vs hype? |
| 20 | `concept` | 1 | 1 | 1 | 1.00 | 0.70 | 67% | 888ms | What sampling strategy is recommended to control cost d |
| 21 | `formula` | 1 | 1 | 1 | 1.00 | 1.00 | 67% | 849ms | How does Contextual Precision contrast Case A and Case  |
| 22 | `structure` | 0 | 1 | 1 | 0.50 | 0.50 | 67% | 767ms | What are the three levels of the RAG Eval Suite? |
| 23 | `code` | 1 | 1 | 1 | 1.00 | 1.00 | 83% | 880ms | In DeepEval GEval, what does strict_mode=True enforce a |
| 24 | `table` | 1 | 1 | 1 | 1.00 | 0.92 | 33% | 837ms | What is the difference between non-adversarial and adve |
| 25 | `table` | 1 | 1 | 1 | 1.00 | 0.93 | 17% | 949ms | In the eval_latency.py live demo results table, what we |
| 26 | `concept` | 1 | 1 | 1 | 1.00 | 0.92 | 50% | 836ms | Why should latency never be inspected without tracking  |
| 27 | `casual` | 1 | 1 | 1 | 1.00 | 1.00 | 83% | 812ms | how many repeat runs give reliable API averages? |
| 28 | `concept` | 1 | 1 | 1 | 1.00 | 0.89 | 33% | 763ms | Why must regression checks know the direction of each m |
| 29 | `concept` | 1 | 1 | 1 | 1.00 | 0.67 | 67% | 779ms | Should all LLM evaluation metrics be combined into one  |
| 30 | `fact` | 1 | 1 | 1 | 1.00 | 0.83 | 67% | 819ms | What dashboard name and Slack alert thresholds were con |
