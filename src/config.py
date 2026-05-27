"""Central configuration. Edit here to change models / paths / retrieval params."""
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict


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
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    LLM_MODEL: str = "qwen2.5:3b-instruct"
    OLLAMA_HOST: str = "http://localhost:11434"

    # --- Devices ---
    INGEST_EMBED_DEVICE: str = "auto"   # auto | cuda | mps | cpu
    QUERY_EMBED_DEVICE: str = "cpu"
    RERANK_DEVICE: str = "cpu"

    # --- Chunking ---
    CHUNK_MAX_CHARS: int = 1200
    CHUNK_NEW_AFTER: int = 1000  
    CHUNK_OVERLAP: int = 150
    COMBINE_UNDER_N_CHARS: int = 200  

    # --- Retrieval ---
    BM25_TOP_K: int = 20      
    VECTOR_TOP_K: int = 20    
    RRF_K: int = 60           
    FUSION_TOP_K: int = 20    
    RERANK_TOP_K: int = 5     

    # --- Generation ---
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 1024

    # --- Research & Evaluation Metadata Weights ---
    # Default linear combination parameters for composite scoring
    DEFAULT_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        "w_cross_encoder": 0.50,
        "w_zipf_rarity": 0.15,
        "w_tf_idf": 0.10,
        "w_info_density": 0.15,
        "w_structural_importance": 0.10
    })


config = Config()