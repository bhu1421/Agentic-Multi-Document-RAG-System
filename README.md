# 🧠 Agentic Multi-Document RAG System

A multi-source Retrieval-Augmented Generation (RAG) assistant orchestrated with **LangGraph**, **Qdrant**, **Groq**, **Tavily**, and optional **Redis** caching.

For each query, the pipeline validates input, checks cache, routes intent (`llm_knowledge`, `targeted_search`, `all_docs`, or `web_search`), runs hybrid retrieval (dense MMR + cached BM25 via RRF) with optional cross-encoder reranking and query rewriting, and streams tokens live to the Streamlit UI.

---

## Architecture

```text
Streamlit UI (app.py, ui/)
   │
   ├── Ingestion: loader.py → chunker.py → vectordb.py (Qdrant)
   │
   └── Chat (LangGraph, compiled once, streamed via background thread)
         START → cache_check ──(hit)──► END
                      │
                  guardrail ──(blocked)──► END
                      │
                   router
            ┌─────────┼──────────┐
            ▼         ▼          ▼
        retriever  web_search  generate_answer ──(fallback)──► web_search
            │         │          │
            ▼         └──────────┘
    evaluate_retrieval           │
       ├──(low)──► rewrite_query │ (retries retriever, preserves original query)
       └─(ok)───► generate_answer ──► cache_store ──► END
```

---

## Project Structure

```text
.
├── app.py                   # Streamlit entry point
├── backend/
│   ├── bm25.py              # Cached BM25 index + RRF fusion
│   ├── cache.py             # Redis response cache (corpus/history-scoped)
│   ├── chunker.py           # Format-aware chunking with monotonic chunk_index
│   ├── config.py            # Central configuration constants
│   ├── graph.py             # LangGraph nodes + cached compiled graph
│   ├── guardrail.py         # Deterministic checks + fast-pass + LLM check
│   ├── llm.py               # Cached Groq LLM factory
│   ├── loader.py            # PDF/TXT/MD/CSV, SSRF-safe web, GitHub loaders
│   ├── logger.py            # Centralised stdout logger
│   ├── rag.py               # Live-streaming & sync pipeline entry points
│   ├── retrieval.py         # MMR, parent expansion, optional reranker
│   ├── rewrite.py           # Reuses reranker scores + rewrites search_query
│   ├── router.py            # Pydantic structured-output router
│   ├── state.py             # AgentState TypedDict
│   ├── utils.py             # Pure backend utilities (device, DB reset)
│   └── vectordb.py          # Qdrant client, payload indices, corpus version
├── ui/
│   ├── chat.py              # Chat interface + live token streaming
│   ├── sidebar.py           # Ingestion, per-session toggles, source deletion
│   └── style.py             # Custom CSS
├── eval/                    # Router benchmark script & sample dataset
├── tests/                   # Unit & regression tests (unittest)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart

### Local Python

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env      # Add GROQ_API_KEY (and optional TAVILY_API_KEY)
streamlit run app.py
```

### Docker Compose

```bash
docker compose up -d --build
```

Redis binds to `127.0.0.1:6379` by default. Open `http://localhost:8501`.

---

## Tests & Benchmark

```bash
python -m unittest discover -s tests -v
python eval/benchmark.py
```

> **Note:** [eval/results.md](eval/results.md) is from an earlier run on `llama-3.1-8b-instant` with `indexed_sources=[]` (20 router-only questions). Re-run `python eval/benchmark.py` after updating `LLM_MODEL` in `backend/config.py`.

---

## Known Limitations

- **Single-process local Qdrant**: On-disk SQLite storage uses a file lock, so run a single app instance or switch to a standalone Qdrant server container for horizontal scaling.
- **No user authentication**: `user_id` scoping is enforced in backend queries, but the Streamlit UI currently runs as a single `"public"` user.
- **In-memory BM25 cache**: Cached per `(user_id, corpus_version)` in-process and invalidated on ingest/delete; suited for small-to-medium corpora rather than multi-node deployments.
