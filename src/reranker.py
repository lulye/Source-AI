"""Cross-encoder reranker. Scores (query, passage) pairs jointly for high precision."""
from typing import List, Dict, Any
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str, device: str = "cpu"):
        print(
            f"[Reranker] Loading {model_name} on {device} "
            f"(first run will download weights)..."
        )
        self.model = CrossEncoder(model_name, device=device)
        self.device = device
        print(f"[Reranker] Ready. device={device}")

    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not documents:
            return []
        pairs = [(query, d["text"]) for d in documents]
        scores = self.model.predict(pairs, show_progress_bar=False)
        for d, s in zip(documents, scores):
            d["rerank_score"] = float(s)
        return sorted(documents, key=lambda d: d["rerank_score"], reverse=True)[:top_k]