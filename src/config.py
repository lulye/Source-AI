"""Central configuration. Edit here to change models / paths / retrieval params."""
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Config:
    # --- Paths ---
    DOCUMENTS_DIR: Path = Path("documents")
    DATA_DIR: Path = Path("data")
    CHROMA_DIR: Path = Path("data/chroma")
    BM25_PATH: Path = Path("data/bm25.pkl")
    MANIFEST_PATH: Path = Path("data/manifest.json")  # tracks indexed files
    COLLECTION_NAME: str = "documents"

    # --- Models (all local) ---
    # Multilingual embedder (TR + EN + many others). Strong for retrieval.
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    # Multilingual cross-encoder reranker.
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    # Local LLM via Ollama. Qwen 2.5 7B handles TR well; swap as you like.
    LLM_MODEL: str = "qwen2.5:3b-instruct"
    OLLAMA_HOST: str = "http://localhost:11434"

    # --- Devices ---
    # Ingest does bulk encoding, GPU pays off here.
    INGEST_EMBED_DEVICE: str = "auto"   # auto | cuda | mps | cpu
    # Per-query encoding is one short text — CPU is fine and avoids loading on GPU.
    QUERY_EMBED_DEVICE: str = "cpu"
    # Reranker is fast enough on CPU and avoids GPU contention.
    RERANK_DEVICE: str = "cpu"

    # --- Chunking ---
    # Chunks are bounded by structure (title/section) and by character size.
    CHUNK_MAX_CHARS: int = 1200
    CHUNK_NEW_AFTER: int = 1000  # soft boundary inside a section
    CHUNK_OVERLAP: int = 150
    COMBINE_UNDER_N_CHARS: int = 200  # merge tiny fragments

    # --- Retrieval ---
    BM25_TOP_K: int = 20      # BM25 candidates
    VECTOR_TOP_K: int = 20    # dense candidates
    RRF_K: int = 60           # RRF constant (standard value)
    FUSION_TOP_K: int = 20    # candidates surviving RRF -> sent to reranker
    RERANK_TOP_K: int = 5     # final passages sent to the LLM

    # --- Generation ---
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1024


config = Config()