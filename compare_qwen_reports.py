"""Print paired citation outcomes from two Riverglass benchmark JSON reports."""

from collections import Counter
import json
from pathlib import Path
import sys

from benchmark_retrieval import load_dataset
from benchmark_qwen import REVISIONS, summarize


def outcome(row):
    if row["status"] == "answered":
        return "exact" if row["exact_sources"] else "mismatch"
    return row["status"]


def paired_rows(small, large):
    if not small["input_sha256"] or small["input_sha256"] != large["input_sha256"]:
        raise ValueError("Reports must use the same questions and evidence")
    columns = []
    for size, report in zip(("1.5B", "7B"), (small, large)):
        if (report["size"] != size or report["revision"] != REVISIONS[size]
                or report["quantization"] != "Q4_K_M"):
            raise ValueError(f"Expected the pinned {size} model")
        rows = {}
        for row in report["queries"]:
            key = (row["split"], row["id"])
            if key in rows:
                raise ValueError(f"Duplicate case {key}")
            rows[key] = row
        columns.append(rows)

    pairs = []
    for split in ("development", "held-out"):
        for case in load_dataset(split=split)[1]["queries"]:
            key = (split, case["id"])
            pair = []
            for rows in columns:
                row = rows.pop(key, None)
                if (row is None or row["question"] != case["question"]
                        or set(row["relevant_ids"]) != set(case["relevant_ids"])):
                    raise ValueError(f"Missing or changed case {key}")
                if row["status"] not in {"answered", "abstained", "rejected", "unverified"}:
                    raise ValueError(f"Unknown status for {key}")
                cited = {item["source"] for item in row["citations"]}
                exact = row["status"] == "answered" and bool(cited) and cited == set(case["relevant_ids"])
                if exact != row["exact_sources"]:
                    raise ValueError(f"Inconsistent citation score for {key}")
                pair.append(row)
            pairs.append(tuple(pair))
    if any(columns):
        raise ValueError("Unexpected cases in report")
    return pairs


def compare(small, large):
    pairs = paired_rows(small, large)
    for split in ("development", "held-out"):
        subset = [(a, b) for a, b in pairs if a["split"] == split]
        changes = Counter((a["exact_sources"], b["exact_sources"])
                          for a, b in subset if a["relevant_ids"])
        yield {
            "split": split,
            "both": changes[True, True], "neither": changes[False, False],
            "only_1.5B": changes[True, False], "only_7B": changes[False, True],
            "1.5B": summarize([a for a, b in subset]),
            "7B": summarize([b for a, b in subset]),
            "outcomes": {a["id"]: [outcome(a), outcome(b)] for a, b in subset},
        }


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".rag-cache")
    reports = [json.loads((folder / f"qwen-{size}.json").read_text(encoding="utf-8"))
               for size in ("1.5B", "7B")]
    print(json.dumps(list(compare(*reports)), indent=2))
