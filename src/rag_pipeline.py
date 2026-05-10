"""End-to-end RAG pipeline (query side).

Note on device choice:
    The pipeline runs *queries*. A single query is one short text → CPU is fine
    and keeps GPU memory free / avoids cold-loading. Bulk indexing happens in
    ingest.py with its own Embedder on GPU when available.

Query flow:
    query
      -> Embedder.embed_query  +  BM25.query
      -> RRF fusion
      -> CrossEncoder rerank
      -> Ollama LLM (with cited context)
"""
from typing import List, Dict, Any, Iterator, Tuple

from .config import config
from .embedder import Embedder
from .vector_store import VectorStore
from .bm25_store import BM25Store
from .retriever import HybridRetriever
from .reranker import Reranker
from .llm import OllamaLLM


class RAGPipeline:
    def __init__(self) -> None:
        # CPU on purpose — see module docstring.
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

    # --- Retrieval only (handy for debugging / search-without-LLM) ---
    def search(self, query: str) -> List[Dict[str, Any]]:
        candidates = self.retriever.retrieve(
            query,
            vector_top_k=config.VECTOR_TOP_K,
            bm25_top_k=config.BM25_TOP_K,
            fusion_top_k=config.FUSION_TOP_K,
            rrf_k=config.RRF_K,
        )
        return self.reranker.rerank(query, candidates, top_k=config.RERANK_TOP_K)

    # --- Full answer ---
    def answer(self, query: str) -> Dict[str, Any]:
        sources = self.search(query)
        if not sources:
            return {
                "answer": "I couldn't find anything relevant in the indexed documents.",
                "sources": [],
            }
        return {
            "answer": self.llm.generate(query, sources),
            "sources": sources,
        }

    # --- Streaming answer (for the UI) ---
    def stream_answer(
        self, query: str
    ) -> Tuple[Iterator[str], List[Dict[str, Any]]]:
        sources = self.search(query)
        if not sources:
            def _empty():
                yield "I couldn't find anything relevant in the indexed documents."
            return _empty(), []
        return self.llm.stream(query, sources), sources