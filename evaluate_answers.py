"""Run the complete answer pipeline on one Riverglass question split."""

import argparse
import json
import sys
from pathlib import Path

from benchmark_retrieval import DATASETS, load_dataset
from model_answers import MODEL_ID, REVISION, PolicyQA


def evaluate_answers(labels, qa):
    rows = []
    for case in labels["queries"]:
        result = qa.answer(case["question"], include_rankings=True, diagnose_rejections=True)
        cited = {item["source"] for item in result["citations"]}
        relevant = set(case["relevant_ids"])
        if "rejection" in result:
            trace = result["rejection"]
            selected = {item["source"] for item in trace["selected"]}
            trace["missing_from_top_five"] = sorted(relevant.difference(result["reranked_top_five"]))
            trace["missing_from_selection"] = sorted(relevant - selected)
            trace["extra_in_selection"] = sorted(selected - relevant)
        rows.append({
            **case, **result,
            "citations_match_labels": result["status"] == "answered" and bool(cited) and cited <= relevant,
            "citations_match_all_labels": result["status"] == "answered" and bool(cited) and cited == relevant,
        })
    positive = [row for row in rows if row["relevant_ids"]]
    negative = [row for row in rows if not row["relevant_ids"]]
    return {
        "model": {"id": MODEL_ID, "revision": REVISION}, "dataset": labels["version"], "split": labels["split"],
        "answerable": len(positive), "answered": sum(row["status"] == "answered" for row in positive),
        "answered_with_relevant_citations": sum(row["citations_match_labels"] for row in positive),
        "answered_with_all_and_only_relevant_citations": sum(row["citations_match_all_labels"] for row in positive),
        "unanswerable": len(negative), "correct_abstentions": sum(row["status"] == "abstained" for row in negative),
        "support_check_rejected_answerable": sum(row.get("reason") == "support_check_rejected" for row in positive),
        "support_check_rejected_unanswerable": sum(row.get("reason") == "support_check_rejected" for row in negative),
        "model_reported_unknown_unanswerable": sum(row.get("reason") == "model_reported_unknown" for row in negative),
        "false_answers": sum(row["status"] == "answered" for row in negative),
        "unverified_outputs": sum(row["status"] == "unverified" for row in rows),
        "queries": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replay-output", type=Path, help="Separate single-passage refusal experiment")
    parser.add_argument("--split", choices=("development", "held-out"), default="development")
    parser.add_argument("--dataset", choices=tuple(DATASETS), default="riverglass")
    args = parser.parse_args(argv)
    if args.replay_output and args.dataset != "riverglass":
        parser.error("Refusal replay needs the Riverglass sentence labels")
    if args.output and args.replay_output and args.output.resolve() == args.replay_output.resolve():
        parser.error("Use a separate path for replay output")
    corpus, labels = load_dataset(DATASETS[args.dataset], split=args.split)
    qa = PolicyQA(corpus["passages"], cache_path=Path(f".rag-cache/{args.dataset}-dense.json"))
    report = evaluate_answers(labels, qa)
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    if args.replay_output:
        from replay_refusals import replay

        trial = replay(report, corpus["passages"], qa.model)
        args.replay_output.write_text(json.dumps(trial, indent=2) + "\n", encoding="utf-8")
        print("Refusal replay", json.dumps(trial), file=sys.stderr)


if __name__ == "__main__":
    main()
