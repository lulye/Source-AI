"""Local LLM via Ollama. No external API calls."""
from typing import List, Dict, Any, Iterator, Tuple
import ollama


SYSTEM_PROMPT = """You are a careful, precise document assistant.

Rules:
- Answer ONLY using the information in the provided context.
- If the context does not contain enough information to answer, say so explicitly.
- Be concise and accurate. When useful, quote short relevant phrases.
- Cite sources inline as [source: <filename>, page: <N>] where N is given.
- Reply in the same language as the user's question.
"""




def format_context(documents: List[Dict[str, Any]]) -> str:
    parts = []
    for i, doc in enumerate(documents, 1):
        meta = doc.get("metadata", {}) or {}
        source = meta.get("source", "unknown")
        page = meta.get("page_number")
        header = f"[Doc {i} | source: {source}"
        if page not in (None, ""):
            header += f" | page: {page}"
        header += "]"
        parts.append(f"{header}\n{doc['text']}")
    return "\n\n---\n\n".join(parts)


def build_user_prompt(query: str, documents: List[Dict[str, Any]]) -> str:
    return f"Context:\n{format_context(documents)}\n\nQuestion: {query}"


class OllamaLLM:
    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ):
        self.client = ollama.Client(host=host)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    # --- Health checks ---
    def check(self) -> Tuple[bool, str]:
        """(is_ready, error_message). Distinguishes 'Ollama down' from 'model missing'."""
        try:
            self.client.show(self.model)
            return True, ""
        except Exception as e:
            msg = str(e).lower()
            if "connection" in msg or "refused" in msg or "ECONNREFUSED" in msg:
                return False, (
                    "Cannot reach Ollama. Make sure it's running:\n"
                    "  ollama serve\n"
                    "(install from https://ollama.com)"
                )
            return False, (
                f"Model `{self.model}` not found in Ollama. Pull it with:\n"
                f"  ollama pull {self.model}"
            )

    # --- Generation ---
    def _options(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "num_predict": self.max_tokens,
        }

    def generate(self, query: str, documents: List[Dict[str, Any]]) -> str:
        resp = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, documents)},
            ],
            options=self._options(),
        )
        return resp["message"]["content"]

    def stream(self, query: str, documents: List[Dict[str, Any]]) -> Iterator[str]:
        stream = self.client.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(query, documents)},
            ],
            options=self._options(),
            stream=True,
        )
        for chunk in stream:
            yield chunk["message"]["content"]
