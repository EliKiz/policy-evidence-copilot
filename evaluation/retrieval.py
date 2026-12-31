"""Measure retrieval with and without reranking against versioned relevance labels."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from policy_copilot.access import allowed_roles, visible
from policy_copilot.lexical import Retriever
from evaluation.metrics import ranking_metrics, summarize_rankings


DATASET = Path(__file__).resolve().parents[1] / "data" / "retrieval_v2"


def has_nonempty_strings(entry, fields):
    return isinstance(entry, dict) and all(
        isinstance(entry.get(field), str) and entry[field].strip() for field in fields
    )


def load_dataset(directory=DATASET, *, split=None):
    corpus = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    filename = "held_out.json" if split == "held-out" else "queries.json"
    labels = json.loads((directory / filename).read_text(encoding="utf-8"))
    if corpus["version"] != labels["version"]:
        raise ValueError("Corpus and relevance labels must have the same version")
    if labels.get("split") not in ("development", "held-out"):
        raise ValueError("Specify a development or held-out query split")

    if split is not None and labels["split"] != split:
        raise ValueError(f"Expected {split} labels in {filename}")

    passages = corpus["passages"]
    # Questions are asked without a role, so limited passages can be neither found nor labeled.
    passages[:] = [passage for passage in passages if visible(allowed_roles(passage), None)]
    if any(not has_nonempty_strings(passage, ("id", "text")) for passage in passages):
        raise ValueError("Every passage needs a non-empty ID and text")
    passage_ids = {passage["id"] for passage in passages}
    if len(passage_ids) != len(passages):
        raise ValueError("Duplicate passage ID")
    texts = {passage["id"]: passage["text"] for passage in passages if "duplicate_of" not in passage}
    if any("duplicate_of" in p and texts.get(p["duplicate_of"]) != p["text"] for p in passages):
        raise ValueError("A duplicate must repeat the text of its original passage")
    if len(passage_ids) <= 5:
        raise ValueError("The corpus needs more than five passages to measure top-five retrieval")
    queries = labels["queries"]
    query_ids = set()
    for query in queries:
        if not has_nonempty_strings(query, ("id", "question")):
            raise ValueError("Every query needs a non-empty ID and question")
        key, relevant = query["id"], query.get("relevant_ids")
        if key in query_ids:
            raise ValueError(f"Duplicate query ID: {key}")
        query_ids.add(key)
        if not isinstance(relevant, list) or any(not isinstance(item, str) for item in relevant):
            raise ValueError(f"Query {key} must list its relevant passage IDs")
        if len(set(relevant)) != len(relevant):
            raise ValueError(f"Duplicate relevant passage ID for query {key}")
        if not set(relevant) <= texts.keys():
            raise ValueError(f"Unknown relevant passage ID for query {key}")
    if not any(query["relevant_ids"] for query in queries):
        raise ValueError("The benchmark requires answerable queries")
    return corpus, labels


def original_ids(corpus):
    """Map each passage ID to itself, or to its original for verbatim copies. Labels name originals only."""
    return {passage["id"]: passage.get("duplicate_of", passage["id"]) for passage in corpus["passages"]}


def evaluate(directory=DATASET, *, method="lexical", cache_path=None, split=None):
    return evaluate_methods(directory, (method,), cache_path=cache_path, split=split)[method]


def evaluate_methods(directory, methods, *, cache_path=None, rerank=False, split=None):
    corpus, labels = load_dataset(directory, split=split)
    reports = {}
    for method in methods:
        if method == "lexical":
            retriever = Retriever(corpus["passages"])
        elif method == "dense":
            from policy_copilot.dense_retrieval import DenseRetriever, MiniLMEncoder

            retriever = DenseRetriever(corpus["passages"], MiniLMEncoder(), cache_path)
        else:
            raise ValueError(f"Unsupported retriever: {method}")

        candidates, retrieval_times = timed_rankings(
            labels["queries"], lambda query: retriever.search(query["question"], k=20)
        )
        candidate_ids = [[hit.source for hit in hits] for hits in candidates]
        report = build_report(corpus, labels, method, candidate_ids, candidate_ids)
        if method == "dense":
            report["embedding_model"] = retriever.metadata
        if rerank:
            report["mean_query_latency_ms"] = fmean(retrieval_times) * 1000
        reports[method] = report

        if method == "dense" and rerank:
            from policy_copilot.reranking import MiniLMReranker, rerank_hits

            scorer = MiniLMReranker()
            reranked, reranking_times = timed_rankings(
                zip(labels["queries"], candidates, strict=True),
                lambda pair: rerank_hits(pair[0]["question"], pair[1], scorer),
            )
            ranked_ids = [[hit.source for hit in hits] for hits in reranked]
            reranked_report = build_report(corpus, labels, "dense_reranked", candidate_ids, ranked_ids)
            reranked_report["embedding_model"] = retriever.metadata
            reranked_report["reranking_model"] = scorer.identity
            reranked_report["mean_query_latency_ms"] = (fmean(retrieval_times) + fmean(reranking_times)) * 1000
            reranked_report["evidence_changes_at_5"] = evidence_changes(
                corpus, report["queries"], reranked_report["queries"]
            )
            reranked_report["first_hit_rank_changes_at_5"] = first_hit_rank_changes(
                report["queries"], reranked_report["queries"]
            )
            reports["dense_reranked"] = reranked_report
    return reports


def paired_answerable_rows(dense_rows, reranked_rows):
    """Match the queries that contribute to retrieval metrics."""
    for before, after in zip(dense_rows, reranked_rows, strict=True):
        if before["id"] != after["id"]:
            raise ValueError("Expected matching query IDs")
        if set(before["relevant_ids"]) != set(after["relevant_ids"]):
            raise ValueError("Expected matching relevance labels")
        if before["relevant_ids"]:
            yield before, after


def first_hit_rank_changes(dense_rows, reranked_rows):
    """Show which questions changed MRR@5, including hits entering or leaving the top five."""
    def rank(row):
        # The scorer returns exactly zero or 1/r for a physical rank r in 1..5.
        score = row["reciprocal_rank_at_5"]
        return round(1 / score) if score else None

    changes = []
    for before, after in paired_answerable_rows(dense_rows, reranked_rows):
        old, new = rank(before), rank(after)
        if old != new:
            changes.append({"id": before["id"], "before": old, "after": new})
    return changes


def evidence_changes(corpus, dense_rows, reranked_rows):
    """Compare relevant originals in the same queries before and after reranking."""
    originals = original_ids(corpus)
    changes = []
    for before, after in paired_answerable_rows(dense_rows, reranked_rows):
        relevant = set(before["relevant_ids"])
        dense = relevant.intersection(originals[key] for key in before["top_five"])
        reranked = relevant.intersection(originals[key] for key in after["top_five"])
        if dense != reranked:
            changes.append({
                "id": before["id"],
                "gained": sorted(reranked - dense),
                "lost": sorted(dense - reranked),
            })
    return changes


def timed_rankings(items, rank):
    rankings, elapsed = [], []
    for item in items:
        start = perf_counter()
        rankings.append(rank(item))
        elapsed.append(perf_counter() - start)
    return rankings, elapsed


def build_report(corpus, labels, method, candidate_ids, ranked_ids):
    originals = original_ids(corpus)
    answerable = []
    with_candidates = 0
    rows = []
    for query, candidates, ranked in zip(labels["queries"], candidate_ids, ranked_ids, strict=True):
        relevant = query["relevant_ids"]
        row = {
            "id": query["id"],
            "question": query["question"],
            "relevant_ids": relevant,
            "candidate_ids_at_20": candidates,
            "top_five": ranked[:5],
        }
        if relevant:
            answerable.append((ranked[:5], relevant, candidates))
            row.update(ranking_metrics(ranked[:5], relevant, originals=originals))
        else:
            row["has_candidates"] = bool(candidates)
            with_candidates += row["has_candidates"]
        rows.append(row)

    return {
        "dataset_version": corpus["version"],
        "split": labels["split"],
        "retriever": method,
        "passage_count": len(corpus["passages"]),
        "answerable_count": len(answerable),
        "unanswerable_count": len(rows) - len(answerable),
        "unanswerable_with_candidates": with_candidates,
        "ranking": summarize_rankings(answerable, originals=originals),
        "queries": rows,
    }


# Current result, not a target. Lower it when retrieval improves.
MAX_MISSED = 1


def check_development(report):
    """Limit the development questions whose labeled passages are not all in the top five."""
    if report["split"] != "development":
        raise ValueError("Expected a development report")
    missed = [row["id"] for row in report["queries"] if row["relevant_ids"] and row["recall_at_5"] < 1]
    if len(missed) > MAX_MISSED:
        raise ValueError(f"More than {MAX_MISSED} questions miss relevant passages in the top five: "
                         + ", ".join(missed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=("lexical", "dense", "compare"), default="lexical")
    parser.add_argument("--split", choices=("development", "held-out"), default="development")
    parser.add_argument("--rerank", action="store_true", help="include dense reranking in the comparison")
    parser.add_argument("--index", type=Path, default=Path(".rag-cache/riverglass-dense.json"))
    args = parser.parse_args()
    if args.rerank and args.retriever != "compare":
        parser.error("--rerank requires --retriever compare")
    try:
        if args.retriever == "compare":
            report = evaluate_methods(
                DATASET, ("lexical", "dense"), cache_path=args.index, rerank=args.rerank, split=args.split
            )
        else:
            report = evaluate(method=args.retriever, cache_path=args.index, split=args.split)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
