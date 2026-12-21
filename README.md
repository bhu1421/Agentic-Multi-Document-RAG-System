# 📚 Personal Document & Study Assistant

A focused, trustworthy Retrieval-Augmented Generation (RAG) assistant for studying, querying, and verifying personal documents (PDF, TXT, Markdown, CSV), backed by **Pinecone Serverless** and **Groq**.

Built around **three things that actually matter** for document Q&A:
1. **History-aware retrieval** — follow-ups (*"What are his projects?"*) are rewritten into standalone search queries before routing/retrieval.
2. **Inline page citations** — every claim cites `[filename, p.X]`, and missing facts are explicitly reported instead of guessed.
3. **Fast CPU reranking on by default** — uses `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB) for higher precision and calibrated relevance scores.

---

## Architecture

```text
Streamlit UI (app.py, ui/)
   │
   ├── Ingestion: loader.py → chunker.py ({parent_id}:{chunk_index}) → vectordb.py (Pinecone)
   │
   └── Chat (LangGraph, compiled once, streamed live)
         START → guardrail (deterministic, 0 LLM calls) ──(blocked)──► END
                      │
                contextualize  (only when chat_history is non-empty)
                      │
                   router
                ┌─────┴─────┐
                ▼           ▼
            retriever   generate_answer (general_knowledge)
     (Pinecone query + O(1) ±1 neighbor fetch + CPU rerank)
                │
                ▼
         evaluate_retrieval (reuses reranker logits)
           ├──(low)──► rewrite_query ──► retriever (max 1 retry)
           └─(ok)───► generate_answer (strict inline [file, p.X] citations) ──► END
```

---

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env      # Add GROQ_API_KEY and PINECONE_API_KEY
streamlit run app.py
```

Or with Docker:

```bash
docker compose up -d --build
```

Open `http://localhost:8501`. The Pinecone serverless index (`study-assistant`, dim `384`, cosine) is created automatically on first upload.

### Optional LangSmith Tracing & Feedback

Set `LANGCHAIN_API_KEY` and `LANGCHAIN_TRACING_V2=true` in `.env` to trace runs and enable `👍` / `👎` feedback buttons below answers.

---

## Tests & Evaluation

```bash
python -m unittest discover -s tests -v
python eval/retrieval_eval.py
```

---

## Known Limitations

- **Single-user local library manifest**: Indexed filenames are tracked in `uploaded_docs/.sources.json` for fast UI display without burning Pinecone read units; deleting vectors directly in the Pinecone dashboard won't update that file automatically.
- **PDF layout parsing**: Uses `PyMuPDFLoader`; complex multi-column tables may lose formatting.
- **Small synthetic eval**: `eval/retrieval_dataset.json` covers 10 short docs / 12 queries for fast offline checks.
