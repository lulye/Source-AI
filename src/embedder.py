"""Embedding model wrapper. Uses sentence-transformers locally.

The `device` argument controls where the model runs:
- "auto"  -> CUDA if available, else MPS (Apple), else CPU
- "cuda" / "mps" / "cpu" -> forced

Used twice with different devices in this project:
- ingest.py creates an Embedder with device="auto" (GPU when present, faster bulk encoding)
- rag_pipeline.py creates an Embedder with device="cpu" (single-query latency is similar on CPU)
"""
from typing import List
import torch
from sentence_transformers import SentenceTransformer


def _resolve_device(device: str) -> str:
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return device


class Embedder:
    def __init__(self, model_name: str, device: str = "auto"):
        self.device = _resolve_device(device)
        print(
            f"[Embedder] Loading {model_name} on {self.device} "
            f"(first run will download weights)..."
        )
        self.model = SentenceTransformer(model_name, device=self.device)
        self.dim = self.model.get_sentence_embedding_dimension()
        print(f"[Embedder] Ready. dim={self.dim}, device={self.device}")

    def embed_documents(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        # Bigger batch for GPU; tiny batch on CPU stays kind to RAM.
        if self.device in ("cuda", "mps") and batch_size < 32:
            batch_size = 32
        embs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # cosine-ready
            convert_to_numpy=True,
        )
        return embs.tolist()

    def embed_query(self, text: str) -> List[float]:
        emb = self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb.tolist()