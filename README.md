# Local RAG Document Assistant

Domain-agnostic Retrieval-Augmented Generation system.
Drop any documents (medical, legal, financial, technical, etc.) into `documents/`, run the app, and chat with them. **All models run locally — no API keys, no external calls.**

## Architecture

```
                    documents/
                       │
                       ▼
        Unstructured.io  (parse any format → elements with structure)
                       │
                       ▼
         chunk_by_title  (size-bounded, structure-respecting chunks)
                       │
            ┌──────────┴──────────┐
            ▼                     ▼
   bge-m3 embeddings        rank_bm25 (sparse)
       (GPU at ingest)
            │                     │
            ▼                     ▼
        ChromaDB              BM25 index
            │                     │
            └──────────┬──────────┘
                       ▼
                user query
                       │
            ┌──────────┴──────────┐
            ▼                     ▼
   dense top-20            BM25 top-20
   (CPU at query time)
            └──────────┬──────────┘
                       ▼
            Reciprocal Rank Fusion (k=60)
                       │
                       ▼
       bge-reranker-v2-m3 cross-encoder → top-5
                  (CPU)
                       │
                       ▼
                Ollama LLM
                  (Qwen 2.5 7B by default — TR/EN/multi)
                       │
                       ▼
             grounded answer + cited sources
```

| Stage      | Component                  | Device           |
|------------|----------------------------|------------------|
| Parse      | `unstructured.partition`   | CPU              |
| Chunk      | `chunk_by_title`           | CPU              |
| Embed (ingest) | `BAAI/bge-m3`          | **GPU if available**, else CPU |
| Embed (query)  | `BAAI/bge-m3`          | CPU (single short query) |
| Vector DB  | ChromaDB (persistent)      | -                |
| Sparse     | `rank_bm25` (BM25Okapi)    | -                |
| Fusion     | RRF (k = 60)               | -                |
| Rerank     | `BAAI/bge-reranker-v2-m3`  | CPU              |
| LLM        | Ollama (`qwen2.5:7b-instruct`) | Ollama-managed (its own GPU/CPU choice) |

## Startup behavior

When you launch `streamlit run app.py`, the app does this **before** the chat is interactive:

1. List files in `documents/`.
2. Compare them against `data/manifest.json`. If anything changed (new file, removed file, mtime/size differs) → **auto-ingest**.
   - Embedding during ingest uses GPU when available.
3. Preload the query-side embedder (CPU) and the reranker (CPU). Weights are downloaded on first run; subsequent launches use the local Hugging Face cache.
4. Health-check Ollama. If the daemon isn't running or the model isn't pulled, you get an actionable error.

After all of that the chat box appears. So when you ask a question, every model is already in memory.

The sidebar still has a **Force re-index** button for the times you want to rebuild from scratch even when nothing changed.

## Setup

### 1. Python deps

Python 3.10+ recommended.

```bash
pip install -r requirements.txt
```

> **System packages for PDF parsing.** `unstructured` may need `poppler-utils` (PDF) and `tesseract-ocr` (scanned PDFs). Install with your OS package manager if needed:
> - macOS: `brew install poppler tesseract`
> - Ubuntu: `sudo apt-get install poppler-utils tesseract-ocr`

### 2. Install Ollama and pull the model

Install from <https://ollama.com>, then:

```bash
ollama pull qwen2.5:7b-instruct
```

Want a different model? Edit `LLM_MODEL` in `src/config.py` and `ollama pull` that one.

### 3. Add documents

Drop files into `documents/`. Supported: `.pdf .docx .doc .txt .md .html .htm .pptx .ppt .xlsx .xls .csv .eml .rtf`.

### 4. Run the app

```bash
streamlit run app.py
```

You can also index from the CLI (useful for headless boxes):

```bash
python ingest.py                 # auto-pick GPU/CPU
python ingest.py --device cpu    # force CPU
python ingest.py --device cuda   # force CUDA
```

## Configuration

Everything tunable lives in `src/config.py`:

- model names (embedder / reranker / LLM)
- **device per stage** (`INGEST_EMBED_DEVICE`, `QUERY_EMBED_DEVICE`, `RERANK_DEVICE`)
- chunk sizes, overlap
- retrieval `top_k` at every stage, RRF constant
- LLM temperature, max tokens

## Project layout

```
.
├── app.py                     # Streamlit chat UI
├── ingest.py                  # Build / rebuild the indices
├── requirements.txt
├── README.md
├── documents/                 # ← put your files here
├── data/                      # ← created at runtime
│   ├── chroma/                #     ChromaDB persistent dir
│   ├── bm25.pkl               #     BM25 index
│   └── manifest.json          #     Tracks indexed files for auto re-index
└── src/
    ├── config.py              # All knobs
    ├── document_loader.py     # Unstructured parse + chunk_by_title
    ├── embedder.py            # bge-m3 wrapper, device-aware
    ├── vector_store.py        # ChromaDB wrapper
    ├── bm25_store.py          # rank_bm25 wrapper, persisted via pickle
    ├── retriever.py           # Hybrid retrieval + RRF
    ├── reranker.py            # bge-reranker-v2-m3 cross-encoder
    ├── llm.py                 # Ollama client
    ├── manifest.py            # File-change detection for auto re-index
    └── rag_pipeline.py        # End-to-end orchestration
```