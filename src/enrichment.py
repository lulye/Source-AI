"""Unified module for extracting the 6 core research metadata signals."""
import math
import re
from typing import List, Dict, Any, Set

# Non-semantic stop words for simple local filtering (TR + EN)
STOP_WORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "at", "by", 
    "from", "for", "in", "out", "on", "off", "over", "under", "to", "with", "is", "was",
    "be", "been", "am", "are", "this", "that", "these", "those", "it", "its", "they",
    "ve", "da", "de", "veya", "ile", "için", "olan", "olarak", "bir", "bu", "şu", "o",
    "gibi", "hem", "ise", "mı", "mi", "mu", "mü", "ki", "en", "daha", "her", "şey"
}

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


class MetadataEnricher:
    def __init__(self, raw_chunks: List[Dict[str, Any]]):
        self.raw_chunks = raw_chunks
        self.num_docs = len(raw_chunks)
        self.global_df: Dict[str, int] = {}
        self._compute_global_df()

    def _compute_global_df(self) -> None:
        """Compute Document Frequency (DF) across the entire target ingestion corpus."""
        for chunk in self.raw_chunks:
            unique_tokens = set(tokenize(chunk["text"]))
            for token in unique_tokens:
                self.global_df[token] = self.global_df.get(token, 0) + 1

    def enrich_all(self) -> List[Dict[str, Any]]:
        """Processes each chunk, calculates the 6 metadata signals, and merges them."""
        enriched_chunks = []
        
        for chunk in self.raw_chunks:
            text = chunk["text"]
            metadata = dict(chunk["metadata"])
            tokens = tokenize(text)
            
            if not tokens:
                continue

            # 1 & 2. Local TF-IDF Max & Zipf Rarity Scores
            max_tf_idf = 0.0
            max_zipf = 0.0
            
            # Local term frequencies
            local_tf: Dict[str, int] = {}
            for t in tokens:
                local_tf[t] = local_tf.get(t, 0) + 1

            for token, tf in local_tf.items():
                df = self.global_df.get(token, 1)
                # Classical TF-IDF formula
                tf_idf = (tf / len(tokens)) * math.log(self.num_docs / (1 + df))
                if tf_idf > max_tf_idf:
                    max_tf_idf = tf_idf
                
                # Zipf Rarity (Inverse global document visibility ratio)
                zipf = math.log(self.num_docs / df)
                if zipf > max_zipf:
                    max_zipf = zipf

            # 3. Capitalized Noun-Phrase Entities (Fast, local deterministic NER)
            entities = set(re.findall(r'\b[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ\-.]+(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşüA-ZÇĞİÖŞÜ\-.]+)*\b', text))
            
            # 4. Statistical Local Keywords (High frequency non-stopwords)
            meaningful_tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
            token_counts: Dict[str, int] = {}
            for t in meaningful_tokens:
                token_counts[t] = token_counts.get(t, 0) + 1
            sorted_keywords = sorted(token_counts.keys(), key=lambda x: token_counts[x], reverse=True)[:5]

            # 5. Information Density Ratio
            unique_meaningful = set(meaningful_tokens)
            info_density = len(unique_meaningful) / len(tokens) if tokens else 0.0

            # 6. Structural Importance Scalar
            # Extract basic structural metadata inherited from unstructured chunks
            chunk_index = metadata.get("chunk_index", 10)
            filetype = metadata.get("filetype", "txt")
            
            # Early parts of documents or explicit structural text elements get prioritized
            if chunk_index == 0:
                structural_score = 1.0
            elif chunk_index == 1:
                structural_score = 0.8
            elif chunk_index == 2:
                structural_score = 0.6
            else:
                structural_score = 0.3

            # Update final metadata matrix ensuring primitive type compatibility for ChromaDB
            metadata["tf_idf_importance"] = float(max_tf_idf)
            metadata["zipf_rarity_score"] = float(max_zipf)
            metadata["named_entities"] = ", ".join(list(entities)[:10])
            metadata["keywords"] = ", ".join(sorted_keywords)
            metadata["information_density"] = float(info_density)
            metadata["structural_importance"] = float(structural_score)

            enriched_chunks.append({
                "text": text,
                "metadata": metadata
            })

        return enriched_chunks