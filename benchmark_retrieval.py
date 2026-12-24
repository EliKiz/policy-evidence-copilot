"""Measure retrieval with and without reranking against versioned relevance labels."""

import argparse
import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from copilot import Retriever
from retrieval_metrics import ranking_metrics, summarize_rankings, wilson_interval


DATASET = Path(__file__).resolve().parent / "data" / "retrieval_v1"
DATASETS = {"riverglass": DATASET, "doc2dial": Path(".rag-cache/doc2dial_v1")}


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
    if any(not has_nonempty_strings(passage, ("id", "text")) for passage in passages):
        raise ValueError("Every passage needs a non-empty ID and text")
    passage_ids = {passage["id"] for passage in passages}
    if len(passage_ids) != len(passages):
        raise ValueError("Duplicate passage ID")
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
        if not set(relevant) <= passage_ids:
            raise ValueError(f"Unknown relevant passage ID for query {key}")
    if not any(query["relevant_ids"] for query in queries):
        raise ValueError("The benchmark requires answerable queries")
    return corpus, labels


def evaluate(directory=DATASET, *, method="lexical", cache_path=None, split=None):
    return evaluate_methods(directory, (method,), cache_path=cache_path, split=split)[method]


def evaluate_methods(directory, methods, *, cache_path=None, rerank=False, split=None):
    corpus, labels = load_dataset(directory, split=split)
    reports = {}
    for method in methods:
        if method == "lexical":
            retriever = Retriever(corpus["passages"])
        elif method == "dense":
            from dense_retrieval import DenseRetriever, MiniLMEncoder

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
            from reranking import MiniLMReranker, rerank_hits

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
            reports["dense_reranked"] = reranked_report
    return reports


def timed_rankings(items, rank):
    rankings, elapsed = [], []
    for item in items:
        start = perf_counter()
        rankings.append(rank(item))
        elapsed.append(perf_counter() - start)
    return rankings, elapsed


def build_report(corpus, labels, method, candidate_ids, ranked_ids):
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
            answerable.append((ranked, relevant, candidates))
            row.update(ranking_metrics(ranked, relevant))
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
        "ranking": summarize_rankings(answerable),
        "hit_at_5_ci95": wilson_interval(
            sum(row.get("hit_at_5") == 1 for row in rows), len(answerable)),
        "queries": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=("lexical", "dense", "compare"), default="lexical")
    parser.add_argument("--split", choices=("development", "held-out"), default="development")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="riverglass")
    parser.add_argument("--rerank", action="store_true", help="include dense reranking in the comparison")
    parser.add_argument("--index", type=Path, help="embedding cache, separate for each dataset by default")
    args = parser.parse_args()
    dataset = DATASETS[args.dataset]
    index = args.index or Path(f".rag-cache/{args.dataset}-dense.json")
    if args.rerank and args.retriever != "compare":
        parser.error("--rerank requires --retriever compare")
    try:
        if args.retriever == "compare":
            report = evaluate_methods(
                dataset, ("lexical", "dense"), cache_path=index, rerank=args.rerank, split=args.split
            )
        else:
            report = evaluate(dataset, method=args.retriever, cache_path=index, split=args.split)
    except FileNotFoundError as error:
        if args.dataset != "doc2dial":
            raise
        parser.exit(1, f"Missing {error.filename}. See data/doc2dial_v1/README.md to build this dataset.\n")
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
