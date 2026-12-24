"""Ranking metrics shared by lexical, dense, and reranked retrieval."""

import math
from statistics import fmean


def ranking_metrics(ranked_ids, relevant_ids, k=5):
    """Score one answerable query; unanswerable queries need separate metrics.

    Hit@k is whether any relevant chunk was found. Recall@k is the fraction
    of all relevant chunks found. Only the first occurrence of a chunk
    counts toward the cutoff.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(ranked_ids, (str, bytes)) or isinstance(relevant_ids, (str, bytes)):
        raise ValueError("Pass collections of chunk IDs, not a single string")
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError("Use separate abstention metrics for unanswerable queries")
    top = list(dict.fromkeys(ranked_ids))[:k]
    found = set(top) & relevant
    reciprocal = next((1 / rank for rank, item in enumerate(top, 1)
                       if item in relevant), 0.0)
    return {f"hit_at_{k}": float(bool(found)),
            f"recall_at_{k}": len(found) / len(relevant),
            f"reciprocal_rank_at_{k}": reciprocal}


def wilson_interval(successes, total, z=1.96):
    """95% interval for a proportion, usable for small samples and rates near 0 or 1."""
    if not 0 <= successes <= total or total < 1:
        raise ValueError("Expected 0 <= successes <= total and a positive total")
    rate = successes / total
    scale = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / scale
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / scale
    return [max(0.0, center - margin), min(1.0, center + margin)]


def summarize_rankings(cases, *, k=5):
    """Average answerable queries with (ranked IDs, relevant IDs, candidate IDs).

    Candidate recall uses the first 20 unique chunks before re-ranking.
    Queries without relevance labels belong in a separate abstention evaluation.
    """
    scores = []
    candidate_recalls = []
    for ranked_ids, relevant_ids, candidate_ids in cases:
        if isinstance(relevant_ids, (str, bytes)):
            raise ValueError("Pass a collection of relevant chunk IDs")
        relevant = tuple(relevant_ids)
        scores.append(ranking_metrics(ranked_ids, relevant, k))
        candidate_recalls.append(ranking_metrics(candidate_ids, relevant, 20)["recall_at_20"])
    if not scores:
        raise ValueError("At least one answerable query is required")
    return {
        f"hit_at_{k}": fmean(score[f"hit_at_{k}"] for score in scores),
        f"recall_at_{k}": fmean(score[f"recall_at_{k}"] for score in scores),
        f"mrr_at_{k}": fmean(score[f"reciprocal_rank_at_{k}"] for score in scores),
        "candidate_recall_at_20": fmean(candidate_recalls),
    }
