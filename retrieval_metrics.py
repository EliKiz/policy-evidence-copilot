"""Ranking metrics shared by lexical, dense, and reranked retrieval."""


def ranking_metrics(ranked_ids, relevant_ids, k=5):
    """Score one answerable query; unanswerable queries need separate metrics.

    Hit@k is whether any relevant chunk was found. Recall@k is the fraction
    of all relevant chunks found. Duplicate predictions cannot inflate recall.
    """
    if k < 1:
        raise ValueError("k must be positive")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Use separate abstention metrics for unanswerable queries")
    top = list(ranked_ids)[:k]
    found = set(top) & relevant
    reciprocal = next((1 / rank for rank, item in enumerate(top, 1)
                       if item in relevant), 0.0)
    return {f"hit_at_{k}": float(bool(found)),
            f"recall_at_{k}": len(found) / len(relevant),
            f"reciprocal_rank_at_{k}": reciprocal}
