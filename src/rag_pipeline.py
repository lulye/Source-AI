"""End-to-end Metadata-Aware RAG pipeline (query side)."""
from typing import List, Dict, Any, Iterator, Tuple

from .config import config
from .embedder import Embedder
from .vector_store import VectorStore
from .bm25_store import BM25Store
from .retriever import HybridRetriever
from .reranker import Reranker
from .llm import OllamaLLM
from .evaluation_utils import compute_composite_scores


class RAGPipeline:
    def __init__(self) -> None:
        self.embedder = Embedder(config.EMBEDDING_MODEL, device=config.QUERY_EMBED_DEVICE)
        self.vector_store = VectorStore(config.CHROMA_DIR, config.COLLECTION_NAME)

        self.bm25_store = BM25Store()
        if config.BM25_PATH.exists():
            self.bm25_store.load(config.BM25_PATH)

        self.retriever = HybridRetriever(
            self.embedder, self.vector_store, self.bm25_store
        )
        self.reranker = Reranker(config.RERANKER_MODEL, device=config.RERANK_DEVICE)
        self.llm = OllamaLLM(
            model=config.LLM_MODEL,
            host=config.OLLAMA_HOST,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

    def search(
        self, 
        query: str, 
        custom_weights: Dict[str, float] = None,
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """Executes dual retrieval strategy, cross-encoding, and composite metadata blending."""
        target_weights = custom_weights or config.DEFAULT_WEIGHTS
        target_top_k = top_k or config.RERANK_TOP_K

        # 1. Base Retrieval
        candidates = self.retriever.retrieve(
            query,
            vector_top_k=config.VECTOR_TOP_K,
            bm25_top_k=config.BM25_TOP_K,
            fusion_top_k=config.FUSION_TOP_K,
            rrf_k=config.RRF_K,
        )
        if not candidates:
            return []

        # 2. Primary Neural CrossEncoder Rerank Match
        # Request all elements from fusion pool so normalization bounds scale appropriately
        reranked_candidates = self.reranker.rerank(query, candidates, top_k=len(candidates))

        # 3. Apply Metadata Linear Composite Formulas
        blended_candidates = compute_composite_scores(reranked_candidates, target_weights)

        return blended_candidates[:target_top_k]

    def answer(self, query: str, custom_weights: Dict[str, float] = None) -> Dict[str, Any]:
        sources = self.search(query, custom_weights=custom_weights)
        if not sources:
            return {
                "answer": "I couldn't find anything relevant in the indexed documents.",
                "sources": [],
            }
        return {
            "answer": self.llm.generate(query, sources),
            "sources": sources,
        }

    def stream_answer(
        self, query: str, custom_weights: Dict[str, float] = None
    ) -> Tuple[Iterator[str], List[Dict[str, Any]]]:
        sources = self.search(query, custom_weights=custom_weights)
        if not sources:
            def _empty():
                yield "I couldn't find anything relevant in the indexed documents."
            return _empty(), []
        return self.llm.stream(query, sources), sources