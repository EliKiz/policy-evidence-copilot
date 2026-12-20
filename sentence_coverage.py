"""Audit exact sentences in rendered Riverglass answers without running a model."""

import argparse
import json
from pathlib import Path
import re

from benchmark_retrieval import load_dataset


LABELS = Path(__file__).parent / "data/required_sentences_v1.json"


def sentences(text):
    return set(re.split(r"(?<=[.!?])\s+", text.strip()))


def rendered(row, docs):
    if row["status"] != "answered":
        return set()
    cited = {item["source"]: item["quote"] for item in row["citations"]}
    found = set()
    for line in row["answer"].splitlines():
        match = re.fullmatch(r"(.+) \[([^\[\]]+)\]", line)
        if not match:
            raise ValueError(f"Invalid answer line for {row['id']}")
        text, source = match.groups()
        if source not in docs or cited.get(source) != docs[source]:
            raise ValueError(f"Invalid citation for {row['id']}")
        parts = sentences(text)
        if not parts <= sentences(docs[source]):
            raise ValueError(f"Text outside the cited passage for {row['id']}")
        found.update((source, sentence) for sentence in parts)
    if not found or {source for source, _ in found} != set(cited):
        raise ValueError(f"Inconsistent answer for {row['id']}")
    return found


def audit(report):
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    split = report["split"]
    if split not in ("development", "held-out"):
        raise ValueError("Expected one FP32 answer evaluation split")
    corpus, questions = load_dataset(split=split)
    docs = {p["id"]: p["text"] for p in corpus["passages"]}
    rows = {row["id"]: row for row in report["queries"]}
    if (report["dataset"] != questions["version"] or len(rows) != len(report["queries"])
            or set(rows) != {q["id"] for q in questions["queries"]}):
        raise ValueError("Expected a complete report for the selected dataset")
    results = []
    for case in questions["queries"]:
        key = case["id"]
        row = rows[key]
        if (row["question"] != case["question"] or set(row["relevant_ids"]) != set(case["relevant_ids"])
                or row["status"] not in {"answered", "abstained", "rejected", "unverified"}):
            raise ValueError(f"Invalid report row for {key}")
        if not case["relevant_ids"]:
            continue
        required = labels[key]
        if set(required) != set(case["relevant_ids"]) or any(
            not items or not set(items) <= sentences(docs[source]) for source, items in required.items()
        ):
            raise ValueError(f"Invalid sentence labels for {key}")
        expected = {(source, sentence) for source, items in required.items() for sentence in items}
        actual = rendered(row, docs)
        results.append({"id": key, "status": row["status"], "required": len(expected),
                        "covered": len(expected & actual), "missing": sorted(expected - actual),
                        "additional": sorted(actual - expected)})
    return {
        "split": split, "answerable": len(results),
        "complete": sum(not r["missing"] for r in results),
        "incomplete_answers": [r["id"] for r in results if r["status"] == "answered" and r["missing"]],
        "covered_sentences": sum(r["covered"] for r in results),
        "required_sentences": sum(r["required"] for r in results),
        "queries": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.report.read_text(encoding="utf-8"))), indent=2))
