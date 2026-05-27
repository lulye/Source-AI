"""Evaluation utilities and analytical composite scoring algorithms."""
from typing import List, Dict, Any

def min_max_normalize(val: float, min_v: float, max_v: float) -> float:
    if max_v == min_v:
        return 1.0
    return (val - min_v) / (max_v - min_v)

def compute_composite_scores(
    documents: List[Dict[str, Any]], 
    weights: Dict[str, float]
) -> List[Dict[str, Any]]:
    """Applies the custom research composite score linear framework to all retrieved elements."""
    if not documents:
        return []

    # Gather limits across the dataset for clean normalization boundary mapping
    cross_scores = [d.get("rerank_score", 0.0) for d in documents]
    zipf_scores = [d.get("metadata", {}).get("zipf_rarity_score", 0.0) for d in documents]
    tfidf_scores = [d.get("metadata", {}).get("tf_idf_importance", 0.0) for d in documents]
    density_scores = [d.get("metadata", {}).get("information_density", 0.0) for d in documents]
    struct_scores = [d.get("metadata", {}).get("structural_importance", 0.0) for d in documents]

    min_cross, max_cross = min(cross_scores), max(cross_scores)
    min_zipf, max_zipf = min(zipf_scores), max(zipf_scores)
    min_tfidf, max_tfidf = min(tfidf_scores), max(tfidf_scores)
    min_density, max_density = min(density_scores), max(density_scores)
    min_struct, max_struct = min(struct_scores), max(struct_scores)

    scored_docs = []
    for d in documents:
        meta = d.get("metadata", {}) or {}
        
        # Pull signals & normalize
        n_cross = min_max_normalize(d.get("rerank_score", 0.0), min_cross, max_cross)
        n_zipf = min_max_normalize(meta.get("zipf_rarity_score", 0.0), min_zipf, max_zipf)
        n_tfidf = min_max_normalize(meta.get("tf_idf_importance", 0.0), min_tfidf, max_tfidf)
        n_density = min_max_normalize(meta.get("information_density", 0.0), min_density, max_density)
        n_struct = min_max_normalize(meta.get("structural_importance", 0.0), min_struct, max_struct)

        # Composite Linear Equation Implementation
        composite_score = (
            weights.get("w_cross_encoder", 0.0) * n_cross +
            weights.get("w_zipf_rarity", 0.0) * n_zipf +
            weights.get("w_tf_idf", 0.0) * n_tfidf +
            weights.get("w_info_density", 0.0) * n_density +
            weights.get("w_structural_importance", 0.0) * n_struct
        )
        
        # Mutate document layout safely with breakdown metrics for Streamlit UI graphing
        new_doc = dict(d)
        new_doc["composite_score"] = float(composite_score)
        new_doc["score_breakdown"] = {
            "cross_encoder": float(n_cross * weights.get("w_cross_encoder", 0.0)),
            "zipf_rarity": float(n_zipf * weights.get("w_zipf_rarity", 0.0)),
            "tf_idf": float(n_tfidf * weights.get("w_tf_idf", 0.0)),
            "info_density": float(n_density * weights.get("w_info_density", 0.0)),
            "structural": float(n_struct * weights.get("w_structural_importance", 0.0)),
        }
        scored_docs.append(new_doc)

    # Re-sort using our newly calculated composite metrics
    return sorted(scored_docs, key=lambda x: x["composite_score"], reverse=True)