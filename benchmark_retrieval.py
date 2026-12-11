"""Measure lexical and dense retrieval against a versioned development dataset."""

import argparse
import json
from pathlib import Path

from copilot import Retriever
from retrieval_metrics import ranking_metrics, summarize_rankings


DATASET = Path(__file__).resolve().parent / "data" / "retrieval_v1"


def has_nonempty_strings(entry, fields):
    return isinstance(entry, dict) and all(
        isinstance(entry.get(field), str) and entry[field].strip() for field in fields
    )


def load_dataset(directory=DATASET):
    corpus = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    labels = json.loads((directory / "queries.json").read_text(encoding="utf-8"))
    if corpus["version"] != labels["version"]:
        raise ValueError("Corpus and relevance labels must have the same version")
    if labels.get("split") not in ("development", "held-out"):
        raise ValueError("Specify a development or held-out query split")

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


def evaluate(directory=DATASET, *, method="lexical", cache_path=None):
    corpus, labels = load_dataset(directory)
    if method == "lexical":
        retriever = Retriever(corpus["passages"])
    elif method == "dense":
        from dense_retrieval import DenseRetriever, MiniLMEncoder

        retriever = DenseRetriever(corpus["passages"], MiniLMEncoder(), cache_path)
    else:
        raise ValueError(f"Unsupported retriever: {method}")
    answerable = []
    with_candidates = 0
    rows = []
    for query in labels["queries"]:
        relevant = query["relevant_ids"]
        candidates = [hit.source for hit in retriever.search(query["question"], k=20)]
        row = {
            "id": query["id"],
            "question": query["question"],
            "relevant_ids": relevant,
            "top_five": candidates[:5],
        }
        if relevant:
            answerable.append((candidates, relevant, candidates))
            row.update(ranking_metrics(candidates, relevant))
        else:
            row["has_candidates"] = bool(candidates)
            with_candidates += row["has_candidates"]
        rows.append(row)

    report = {
        "dataset_version": corpus["version"],
        "split": labels["split"],
        "retriever": method,
        "passage_count": len(corpus["passages"]),
        "answerable_count": len(answerable),
        "unanswerable_count": len(rows) - len(answerable),
        "unanswerable_with_candidates": with_candidates,
        "ranking": summarize_rankings(answerable),
        "queries": rows,
    }
    if method == "dense":
        report["embedding_model"] = retriever.metadata
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever", choices=("lexical", "dense", "compare"), default="lexical")
    parser.add_argument("--index", type=Path, default=Path(".rag-cache/riverglass-dense.json"))
    args = parser.parse_args()
    try:
        if args.retriever == "compare":
            report = {
                "lexical": evaluate(),
                "dense": evaluate(method="dense", cache_path=args.index),
            }
        else:
            report = evaluate(method=args.retriever, cache_path=args.index)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
