"""Compare exact vector lookups with identical precomputed MiniLM inputs."""

import json
from statistics import fmean, median
from time import perf_counter_ns

from evaluation.retrieval import build_report, load_dataset, original_ids
from policy_copilot.dense_retrieval import DenseRetriever, MiniLMEncoder
from policy_copilot.vector_store import QdrantIndex


def require_parity(queries, scan, qdrant, originals):
    """Copies of a passage tie, so either one may take the last place among the candidates."""
    changed = []
    for case, a, b in zip(queries, scan, qdrant, strict=True):
        relevant = set(case["relevant_ids"])
        found = [relevant.intersection(originals[source] for source in ids) for ids in (a, b)]
        if a[:5] != b[:5] or found[0] != found[1]:
            changed.append(case["id"])
    if changed:
        raise SystemExit(f"Top five or relevant candidates differ for {changed}")
    print("Matching top five and relevant candidates for every query")


def compare(dense, remote, split):
    corpus, labels = load_dataset(split=split)
    methods = {"scan": dense.search_vector, "qdrant": remote.search_vector}
    samples = {name: [] for name in methods}
    rankings = {name: [] for name in methods}
    for case in labels["queries"]:
        query = dense.encode_query(case["question"])
        for name, lookup in methods.items():
            rankings[name].append([hit.source for hit in lookup(query, 20)])
        for trial in range(10):
            for name in (list(methods) if trial % 2 else reversed(methods)):
                start = perf_counter_ns()
                methods[name](query, 20)
                samples[name].append((perf_counter_ns() - start) / 1e6)
    for name, ids in rankings.items():
        report = build_report(corpus, labels, name, ids, ids)
        print(split, name, json.dumps(report["ranking"]),
              f"mean_ms={fmean(samples[name]):.4f} median_ms={median(samples[name]):.4f}")
    require_parity(labels["queries"], rankings["scan"], rankings["qdrant"], original_ids(corpus))


if __name__ == "__main__":
    data, _ = load_dataset(split="development")
    dense = DenseRetriever(data["passages"], MiniLMEncoder())
    remote = QdrantIndex(dense)
    for split in ("development", "held-out"):
        compare(dense, remote, split)
