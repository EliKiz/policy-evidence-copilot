"""Run the complete answer pipeline on one Riverglass question split."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from evaluation.coverage import audit
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot import tracing
from policy_copilot.model_answers import PolicyQA, model_identity


def evaluate_answers(labels, qa, originals):
    rows = []
    for case in labels["queries"]:
        with tracing.step("evaluation", input=case.get("id")) as span:
            result = qa.answer(case["question"], include_rankings=True, diagnose_rejections=True)
        cited = {originals[item["source"]] for item in result["citations"]}
        relevant = set(case["relevant_ids"])
        if "rejection" in result:
            trace = result["rejection"]
            selected = {originals[item["source"]] for item in trace["selected"]}
            trace["missing_from_top_five"] = sorted(relevant.difference(originals[source] for source in result["reranked_top_five"]))
            trace["missing_from_selection"] = sorted(relevant - selected)
            trace["extra_in_selection"] = sorted(selected - relevant)
        rows.append({
            **case, **result,
            "citations_match_labels": result["status"] == "answered" and bool(cited) and cited <= relevant,
            "citations_match_all_labels": result["status"] == "answered" and bool(cited) and cited == relevant,
            **({"trace_id": span.trace_id} if span.trace_id else {}),
        })
    return summarize(labels, rows)


def summarize(labels, rows):
    positive = [row for row in rows if row["relevant_ids"]]
    negative = [row for row in rows if not row["relevant_ids"]]
    return {
        "model": model_identity(), "dataset": labels["version"], "split": labels["split"],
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


def part(text):
    match = re.fullmatch(r"([1-9]\d*)/([1-9]\d*)", text)
    if not match or int(match[1]) > int(match[2]):
        raise argparse.ArgumentTypeError("Expected a part such as 1/4")
    return int(match[1]), int(match[2])


def join(labels, reports):
    """Combine the reports of all parts, in the order of the questions. The audit rejects a missing one."""
    if any((report["model"], report["dataset"], report["split"]) != (model_identity(), labels["version"], labels["split"])
           for report in reports):
        raise ValueError("The parts come from different models, datasets or splits")
    order = {case["id"]: number for number, case in enumerate(labels["queries"])}
    return summarize(labels, sorted((row for report in reports for row in report["queries"]),
                                    key=lambda row: order[row["id"]]))


def correct_refusal(row):
    """A malformed reply withholds an answer but fails the exam."""
    return row["status"] in ("abstained", "rejected")


def send_scores(report):
    """Score each traced question with the measures used by the quality gate."""
    complete = {row["id"]: not row["missing"] and row["exact_sources"] for row in audit(report)["queries"]}
    for row in report["queries"]:
        if "trace_id" not in row:
            continue
        if row["id"] in complete:
            tracing.score(row["trace_id"], "complete answer", complete[row["id"]])
        else:
            tracing.score(row["trace_id"], "correct refusal", correct_refusal(row))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("development", "held-out"), default="development")
    parser.add_argument("--part", type=part, help="Ask only one part of the questions, such as 1/4")
    parser.add_argument("--join", type=Path, nargs="+", metavar="REPORT", help="Combine the reports of all parts instead")
    args = parser.parse_args(argv)
    corpus, labels = load_dataset(split=args.split)
    if args.part:
        number, count = args.part
        labels["queries"] = labels["queries"][number - 1::count]
    if args.join:
        report = join(labels, [json.loads(path.read_text(encoding="utf-8")) for path in args.join])
    else:
        qa = PolicyQA(corpus["passages"])
        with tracing.session(f"{args.split} {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S}"):
            report = evaluate_answers(labels, qa, original_ids(corpus))
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)
    # Scores need the complete report, and the parts of a joined one were traced elsewhere.
    if tracing.client() and not (args.part or args.join):
        send_scores(report)


if __name__ == "__main__":
    main()
