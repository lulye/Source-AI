"""Persistent vector store on top of ChromaDB."""
from pathlib import Path
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings


class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str):
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict[str, Any]],
        batch_size: int = 256,
    ) -> None:
        # Chunked inserts (ChromaDB has internal request size limits).
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

    def query(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        out = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        if not out["ids"] or not out["ids"][0]:
            return []
        results = []
        for i in range(len(out["ids"][0])):
            results.append({
                "id": out["ids"][0][i],
                "text": out["documents"][0][i],
                "metadata": out["metadatas"][0][i] if out.get("metadatas") else {},
                "distance": out["distances"][0][i] if out.get("distances") else 0.0,
            })
        return results

    def count(self) -> int:
        return self.collection.count()
