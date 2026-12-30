# 📚 Personal Document & Study Assistant

A focused, trustworthy Retrieval-Augmented Generation (RAG) assistant for studying, querying, and verifying personal documents (PDF, TXT, Markdown, CSV), backed by **Pinecone Serverless** and **Groq**.

Built around **three things that actually matter** for document Q&A:
1. **History-aware retrieval in 1 call** — combines follow-up rewriting and routing into a single structured LLM call (with 0-LLM deterministic filename matching and sidebar document filtering).
2. **Inline page citations & visual preview** — every claim cites `[filename, p.X]`, with expandable cited PDF page previews rendered via `pymupdf` and study modes (`Q&A`, `Explain Simply`, `Quiz Me`, `Summary`).
3. **Fast CPU reranking on by default** — uses `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB) for higher precision and calibrated relevance scores.

---

## Project Structure

```text
.
├── app.py                   # Streamlit entry point
├── backend/
│   ├── config.py            # Settings, logger, device detection, Groq LLM factory
│   ├── ingest.py            # Load & chunk PDF (Markdown tables + optional vision), TXT, MD, CSV
│   ├── vectordb.py          # Pinecone Serverless CRUD, source manifest, reset
│   ├── retrieval.py         # O(1) neighbor chunk fetch & fast CPU reranking
│   ├── query.py             # Router, relevance scoring, and query rewriting
│   ├── graph.py             # ChatState & LangGraph workflow
│   └── pipeline.py          # Live streaming, sync runner, LangSmith feedback
├── ui/
│   ├── chat.py              # Chat UI, citations, relevance bar, feedback
│   ├── sidebar.py           # Upload, reranker toggle, library management
│   └── style.py             # Custom CSS
├── eval/                    # Router & offline retrieval benchmarks
└── tests/                   # 4 grouped unit test files
```

---

## Architecture

```text
Streamlit UI (app.py, ui/)
   │
   ├── Ingestion: ingest.py (load → chunk) → vectordb.py (Pinecone)
   │
   └── Chat (pipeline.py → graph.py, streamed live)
         START → router (query.py: deterministic match + merged contextualize/route)
                ┌─────┴─────┐
                ▼           ▼
            retriever   generate_answer (general_knowledge)
     (Pinecone query + O(1) ±1 neighbor fetch + CPU rerank)
                │
                ▼
         evaluate_retrieval (query.py, reuses reranker logits)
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

### Optional Vision Captioning (Diagrams, Images & Scanned PDFs)

PDF tables and headings are extracted locally via `pymupdf4llm` with no extra API key. To also transcribe diagrams, embedded images, or scanned pages once at upload time, set either `GEMINI_API_KEY` (default `gemini-2.5-flash`) or `OPENAI_API_KEY` (default `gpt-4o-mini`) in `.env`.

### Optional Web Search Fallback (Tavily)

Set `TAVILY_API_KEY` in `.env` to enable **Allow Web Search Fallback** (ON by default when the key is set; toggle OFF in the sidebar for strict doc-only refusals). Missing-doc or general-knowledge queries fall back to Tavily and are clearly labeled `Web Search (not from docs)` with clickable links.

### Optional LangSmith Tracing & Feedback

Set `LANGSMITH_API_KEY` and `LANGSMITH_TRACING=true` in `.env` to trace runs and enable `👍` / `👎` feedback buttons below answers.

---

## Tests & Evaluation

```bash
python -m unittest discover -s tests -v
python eval/1_retrieval_eval.py
```

---

## Known Limitations

- **Single-user local library manifest**: Indexed filenames are tracked in `uploaded_docs/.sources.json` for fast UI display without burning Pinecone read units; deleting vectors directly in the Pinecone dashboard won't update that file automatically.
- **PDF layout parsing**: Stage 1 (`pymupdf4llm`) preserves Markdown tables and headings locally; visual/scanned pages are only captioned when a vision key (`GEMINI_API_KEY` or `OPENAI_API_KEY`) is set.
- **Real-PDF 4-layer eval**: `eval/data/` covers 76 real-world cases on a 98-page PDF (`1_retrieval_eval.py` through `4_ops_eval.py`).
