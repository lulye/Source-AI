"""Hybrid retriever: dense (vector) + sparse (BM25), fused via Reciprocal Rank Fusion."""
from typing import List, Dict, Any

from .embedder import Embedder
from .vector_store import VectorStore
from .bm25_store import BM25Store


def reciprocal_rank_fusion(
    ranked_lists: List[List[Dict[str, Any]]],
    k: int = 60,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """RRF: score(d) = sum_i 1 / (k + rank_i(d)).

    `k` is a smoothing constant; 60 is the standard from the original RRF paper.
    """
    rrf_scores: Dict[str, float] = {}
    docs: Dict[str, Dict[str, Any]] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            doc_id = doc["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
            # Keep first occurrence for the doc's data
            if doc_id not in docs:
                docs[doc_id] = doc

    sorted_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)
    fused = []
    for doc_id in sorted_ids[:top_n]:
        d = dict(docs[doc_id])
        d["rrf_score"] = rrf_scores[doc_id]
        fused.append(d)
    return fused


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_store: BM25Store,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_store = bm25_store

    def retrieve(
        self,
        query: str,
        vector_top_k: int = 20,
        bm25_top_k: int = 20,
        fusion_top_k: int = 20,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        # Dense
        q_emb = self.embedder.embed_query(query)
        vec_hits = self.vector_store.query(q_emb, top_k=vector_top_k)

        # Sparse
        bm25_hits = self.bm25_store.query(query, top_k=bm25_top_k)

        # Fuse
        return reciprocal_rank_fusion(
            [vec_hits, bm25_hits],
            k=rrf_k,
            top_n=fusion_top_k,
        )
