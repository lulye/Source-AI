"""BM25 keyword index. Persisted with pickle."""
import pickle
import re
from pathlib import Path
from typing import List, Dict, Any, Optional

from rank_bm25 import BM25Okapi


# Unicode-aware whitespace/word tokenizer. Works for TR / EN / etc.
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


class BM25Store:
    def __init__(self) -> None:
        self.bm25: Optional[BM25Okapi] = None
        self.ids: List[str] = []
        self.texts: List[str] = []
        self.metadatas: List[Dict[str, Any]] = []

    def build(self, ids: List[str], texts: List[str], metadatas: List[Dict[str, Any]]) -> None:
        self.ids = ids
        self.texts = texts
        self.metadatas = metadatas
        tokenized = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized)

    def query(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if self.bm25 is None or not self.ids:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = []
        for i in order:
            if scores[i] <= 0:
                continue
            results.append({
                "id": self.ids[i],
                "text": self.texts[i],
                "metadata": self.metadatas[i],
                "score": float(scores[i]),
            })
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "bm25": self.bm25,
                    "ids": self.ids,
                    "texts": self.texts,
                    "metadatas": self.metadatas,
                },
                f,
            )

    def load(self, path: Path) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.ids = data["ids"]
        self.texts = data["texts"]
        self.metadatas = data["metadatas"]

    def __len__(self) -> int:
        return len(self.ids)
