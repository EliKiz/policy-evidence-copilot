"""Run the complete answer pipeline on every Riverglass development query."""

import argparse
import json
from pathlib import Path

from benchmark_retrieval import load_dataset
from model_answers import MODEL_ID, REVISION, PolicyQA


def evaluate_answers(labels, qa):
    rows = []
    for case in labels["queries"]:
        result = qa.answer(case["question"])
        cited = {item["source"] for item in result["citations"]}
        relevant = set(case["relevant_ids"])
        rows.append({
            **case, **result,
            "citations_match_labels": bool(cited) and cited <= relevant,
        })
    positive = [row for row in rows if row["relevant_ids"]]
    negative = [row for row in rows if not row["relevant_ids"]]
    return {
        "model": {"id": MODEL_ID, "revision": REVISION}, "dataset": labels["version"], "split": labels["split"],
        "answerable": len(positive), "answered": sum(row["status"] == "answered" for row in positive),
        "answered_with_relevant_citations": sum(row["citations_match_labels"] for row in positive),
        "unanswerable": len(negative), "correct_abstentions": sum(row["status"] == "abstained" for row in negative),
        "support_check_rejected_answerable": sum(row.get("reason") == "support_check_rejected" for row in positive),
        "support_check_rejected_unanswerable": sum(row.get("reason") == "support_check_rejected" for row in negative),
        "model_reported_unknown_unanswerable": sum(row.get("reason") == "model_reported_unknown" for row in negative),
        "false_answers": sum(row["status"] == "answered" for row in negative),
        "unverified_outputs": sum(row["status"] == "unverified" for row in rows),
        "queries": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    corpus, labels = load_dataset()
    report = evaluate_answers(labels, PolicyQA(corpus["passages"]))
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
