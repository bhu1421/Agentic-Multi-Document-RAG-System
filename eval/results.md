# Benchmark Results — Study Assistant Router

> Model: `openai/gpt-oss-20b` | Sample sources: `resume.pdf, study_guide.pdf, notes.md`

| Metric | Value |
|---|---|
| **Routing Accuracy** | **75%** (9/12) |
| **Average Latency** | **3.61s** |

| # | Category | Question | Expected | Actual | Result | Latency |
|---|---|---|---|---|---|---|
| 1 | `greeting` | Hello, how are you? | `general_knowledge` | `general_knowledge` | OK | 0.83s |
| 2 | `concept` | What is gradient descent? | `general_knowledge` | `document_search` | FAIL | 0.78s |
| 3 | `concept` | Explain the difference between supervised and unsupervised learning | `general_knowledge` | `general_knowledge` | OK | 0.64s |
| 4 | `trivial` | What is 2 + 2? | `general_knowledge` | `general_knowledge` | OK | 0.47s |
| 5 | `summary` | Summarize my uploaded resume | `document_search` | `targeted_search` | FAIL | 0.53s |
| 6 | `summary` | What are the key takeaways across all my notes? | `document_search` | `document_search` | OK | 0.51s |
| 7 | `study` | Quiz me on the main topics in my study guide | `document_search` | `document_search` | OK | 6.63s |
| 8 | `comparison` | Compare the two projects described in my documents | `document_search` | `document_search` | OK | 6.47s |
| 9 | `extraction` | What programming languages are mentioned in my resume? | `document_search` | `targeted_search` | FAIL | 6.61s |
| 10 | `targeted` | Summarize resume.pdf | `targeted_search` | `targeted_search` | OK | 6.59s |
| 11 | `targeted` | What does study_guide.pdf say about privacy consent? | `targeted_search` | `targeted_search` | OK | 6.64s |
| 12 | `targeted` | List the deadlines mentioned in notes.md | `targeted_search` | `targeted_search` | OK | 6.57s |
