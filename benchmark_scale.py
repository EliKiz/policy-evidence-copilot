"""Measure single-client vector search in an isolated Qdrant container."""

import argparse
import json
import math
from pathlib import Path
import random
from statistics import fmean, median
import subprocess
import sys
from time import monotonic, perf_counter_ns, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

from benchmark_retrieval import load_dataset
from dense_retrieval import DenseRetriever, MiniLMEncoder
from retrieval_metrics import summarize_rankings


SIZES = (1000, 10000, 100000)
K = 20
CONTAINER = "policy-scale"
TOPICS = ("library card", "parking permit", "museum ticket", "bus pass", "event booking",
          "lab badge", "locker key", "student ID", "pool pass", "campus account")
ACTIONS = ("renewal", "replacement", "registration", "refund", "delivery",
           "activation", "payment", "transfer", "cancellation", "verification")


def passages(size):
    data, _ = load_dataset(split="development")
    docs = [(p["id"], p["text"]) for p in data["passages"]]
    rng = random.Random(2718)
    for i in range(size - len(docs)):
        text = (f"Site {i}: {rng.choice(TOPICS)} {rng.choice(ACTIONS)} "
                f"takes {rng.randint(1, 30)} days.")
        docs.append((f"site/{i}", text))
    return docs


def call(path, method="GET", body=None):
    data = None if body is None else json.dumps(body).encode()
    request = Request("http://127.0.0.1:6333/collections/" + path, data=data,
                      method=method, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        return json.load(response)["result"]


def memory():
    stats = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER],
        text=True, timeout=30)
    return stats.split("/")[0].strip()


def wait_for_graph(path, size):
    deadline = monotonic() + 900
    while monotonic() < deadline:
        info = call(path)
        if (info["status"] == "green" and info["points_count"] == size
                and info["indexed_vectors_count"] == size):
            return info["indexed_vectors_count"]
        sleep(2)
    raise TimeoutError(f"Expected {size} indexed vectors, got {info['indexed_vectors_count']}")


def upload(path, matrix):
    for start in range(0, len(matrix), 256):
        rows = matrix[start:start + 256]
        batch = {"ids": list(range(start, start + len(rows))), "vectors": rows.tolist()}
        call(path + "/points?wait=true", "PUT", {"batch": batch})
    count = call(path + "/points/count", "POST", {"exact": True})["count"]
    if count != len(matrix):
        raise RuntimeError(f"Expected {len(matrix)} points, got {count}")
    before = memory()
    start = monotonic()
    call(path, "PATCH", {"optimizers_config": {"indexing_threshold": 1}})
    indexed = wait_for_graph(path, len(matrix))
    elapsed = monotonic() - start
    return {"indexed": indexed, "build_seconds": round(elapsed, 2),
            "container_before": before, "container_after": memory()}


def summarize(queries, results, reference, timings):
    summary = {"mean_ms": fmean(timings), "median_ms": median(timings),
               "p95_ms": sorted(timings)[math.ceil(.95 * len(timings)) - 1]}
    for k in (5, K):
        summary[f"overlap_at_{k}"] = fmean(
            len(set(a[:k]) & set(b[:k])) / k
            for a, b in zip(results, reference, strict=True))
    for split in ("development", "held-out"):
        summary[split] = summarize_rankings(
            (ids, row["relevant_ids"], ids)
            for (group, row), ids in zip(queries, results, strict=True)
            if group == split and row["relevant_ids"])
    return summary


def measure(path, docs, matrix, queries, vectors):
    import numpy as np

    # Use the application's actual Python ranking loop, without re-encoding.
    class Cached:
        dimensions = matrix.shape[1]
        identity = MiniLMEncoder.identity

        def encode(self, texts):
            return matrix.tolist()

    scan = DenseRetriever([{"id": i, "text": t} for i, t in docs], Cached())
    query_lists = vectors.tolist()

    def numpy_scan(i):
        scores = matrix @ vectors[i]
        best = np.argpartition(-scores, K - 1)[:K]
        return [docs[j][0] for j in best[np.argsort(-scores[best])]]

    def remote(i, ef):
        params = {"exact": True} if ef is None else {"exact": False, "hnsw_ef": ef}
        body = {"query": query_lists[i], "params": params, "limit": K,
                "with_payload": False, "with_vector": False}
        rows = call(path + "/points/query", "POST", body)["points"]
        return [docs[row["id"]][0] for row in rows]

    methods = {"exact": lambda i: remote(i, None), "numpy": numpy_scan,
               "ef64": lambda i: remote(i, 64), "ef256": lambda i: remote(i, 256),
               "python": lambda i: [h.source for h in scan.search_vector(query_lists[i], K)]}
    rankings = {name: [] for name in methods}
    timings = {name: [] for name in methods}
    for lookup in methods.values():
        lookup(0)
    rng = random.Random(42)
    for trial in range(3):
        for i in range(len(queries)):
            order = list(methods)
            rng.shuffle(order)
            for name in order:
                if trial and name == "python":
                    continue
                start = perf_counter_ns()
                ids = methods[name](i)
                timings[name].append((perf_counter_ns() - start) / 1e6)
                if len(set(ids)) != K:
                    raise RuntimeError(f"Incomplete {name} response")
                if not trial:
                    rankings[name].append(ids)
    summary = {name: summarize(queries, ids, rankings["exact"], timings[name])
               for name, ids in rankings.items()}
    row = scan.vectors[0]
    return {"summary": summary, "rankings": rankings, "samples_ms": timings,
            "numpy_bytes": matrix.nbytes,
            "python_vector_bytes_estimate": sys.getsizeof(scan.vectors) + len(docs) * (
                sys.getsizeof(row) + len(row) * sys.getsizeof(row[0]))}


def run(size):
    import numpy as np

    docs = passages(size)
    queries = [(s, q) for s in ("development", "held-out")
               for q in load_dataset(split=s)[1]["queries"]]
    path = "scale_" + uuid4().hex
    call(path, "PUT", {"vectors": {"size": MiniLMEncoder.dimensions, "distance": "Cosine"},
                       "optimizers_config": {"indexing_threshold": 0, "default_segment_number": 1},
                       "hnsw_config": {"m": 16, "ef_construct": 100, "full_scan_threshold": 10}})
    try:
        encoder = MiniLMEncoder()

        def embed(texts):
            return encoder.model.encode(texts, batch_size=128, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

        matrix = embed([text for _, text in docs])
        vectors = embed([q["question"] for _, q in queries])
        report = upload(path, matrix)
        report.update(measure(path, docs, matrix, queries, vectors))
    finally:
        call(path, "DELETE")
    report.update(size=size, model=encoder.identity, queries=queries)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=SIZES)
    args = parser.parse_args()
    report = run(args.size)
    Path(f"scale-{args.size}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SCALE", json.dumps({k: v for k, v in report.items()
                               if k not in {"rankings", "queries", "samples_ms"}}))
