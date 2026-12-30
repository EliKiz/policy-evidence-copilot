"""Audit exact sentences in rendered Riverglass answers without running a model."""

import argparse
import json
from pathlib import Path

from evaluation.retrieval import load_dataset, original_ids
from policy_copilot.ingest import evidence_sentences


LABELS = Path(__file__).resolve().parents[1] / "data/retrieval_v2/required_sentences.json"


def sentences(text):
    return set(evidence_sentences(text))


def rendered(row, docs):
    if row["status"] != "answered":
        return set()
    cited = {item["source"]: item["quote"] for item in row["citations"]}
    # The product renders one original sentence or one full passage per
    # citation. Both can contain newlines, including bracketed text.
    entries = {}
    for source, quote in cited.items():
        if source not in docs or quote != docs[source]:
            raise ValueError(f"Invalid citation for {row['id']}")
        for text in sentences(quote) | {quote}:
            entries[f"{text} [{source}]"] = (source, text)
    found = set()
    answer = row["answer"]
    longest_first = sorted(entries, key=len, reverse=True)
    start = 0
    while start < len(answer):
        entry = next((key for key in longest_first
                      if answer.startswith(key, start) and
                      (start + len(key) == len(answer) or answer[start + len(key)] == "\n")), None)
        if entry is None:
            raise ValueError(f"Invalid answer line for {row['id']}")
        source, text = entries[entry]
        found.update((source, sentence) for sentence in sentences(text))
        start += len(entry) + 1
    if not found or {source for source, _ in found} != set(cited):
        raise ValueError(f"Inconsistent answer for {row['id']}")
    return found


def inspect_withheld(row, docs, expected, originals):
    """Describe the evidence available at each observed step, without assigning blame."""
    result = {"id": row["id"], "reason": row.get("reason"), "stage": "unknown"}
    ranked = row.get("reranked_top_five")
    if ranked is None:
        return result
    if (not isinstance(ranked, list) or len(ranked) > 5
            or any(not isinstance(k, str) or k not in docs for k in ranked)
            or len(set(ranked)) != len(ranked)):
        raise ValueError(f"Invalid ranking for {row['id']}")
    sources = {source for source, _ in expected}
    result["missing_sources"] = sorted(sources.difference(originals[k] for k in ranked))
    if result["missing_sources"]:
        result["stage"] = "retrieval_miss"
    elif row["status"] == "abstained" and row.get("reason") == "model_reported_unknown":
        result["stage"] = "empty_selection"
    elif row["status"] == "rejected" and "rejection" in row:
        trace = row["rejection"]
        if not isinstance(trace, dict):
            raise ValueError(f"Invalid rejection trace for {row['id']}")
        retry = trace.get("full_passages_rechecked")
        items = trace.get("selected")
        if type(retry) is not bool or not isinstance(items, list) or not items:
            raise ValueError(f"Invalid rejection trace for {row['id']}")
        selected = set()
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("sentence"), str):
                raise ValueError(f"Invalid selected evidence for {row['id']}")
            source, text = item.get("source"), item.get("sentence")
            if source not in ranked or text not in sentences(docs[source]):
                raise ValueError(f"Invalid selected evidence for {row['id']}")
            selected.add((originals[source], text))
        used = {source for source, _ in selected}
        final = ({(k, sentence) for k in used for sentence in sentences(docs[k])}
                 if retry else selected)
        result.update(missing_at_selection=sorted(expected - selected),
                      missing_at_final_check=sorted(expected - final),
                      extra_sources=sorted(used - sources))
        if expected <= selected:
            result["stage"] = "complete_selection_rejected"
        elif expected <= final:
            result["stage"] = "complete_retry_rejected"
        else:
            result["stage"] = "incomplete_evidence_rejected"
    return result


def audit(report, dataset=None):
    """Compare a report with its labels. The exam passes its own corpus, questions and sentences."""
    split = report["split"]
    if dataset is None:
        if split not in ("development", "held-out"):
            raise ValueError("Expected one answer evaluation split")
        dataset = *load_dataset(split=split), json.loads(LABELS.read_text(encoding="utf-8"))
    corpus, questions, labels = dataset
    docs = {p["id"]: p["text"] for p in corpus["passages"]}
    originals = original_ids(corpus)
    rows = {row["id"]: row for row in report["queries"]}
    if (report["dataset"] != questions["version"] or len(rows) != len(report["queries"])
            or set(rows) != {q["id"] for q in questions["queries"]}):
        raise ValueError("Expected a complete report for the selected dataset")
    results = []
    withheld = []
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
        actual = {(originals[source], sentence) for source, sentence in rendered(row, docs)}
        if row["status"] != "answered":
            withheld.append(inspect_withheld(row, docs, expected, originals))
        results.append({"id": key, "status": row["status"], "required": len(expected),
                        "exact_sources": {source for source, _ in actual} == set(required),
                        "covered": len(expected & actual), "missing": sorted(expected - actual),
                        "additional": sorted(actual - expected)})
    return {
        "split": split, "answerable": len(results),
        "complete": sum(not r["missing"] for r in results),
        "complete_with_exact_sources": sum(not r["missing"] and r["exact_sources"] for r in results),
        "incomplete_answers": [r["id"] for r in results if r["status"] == "answered" and r["missing"]],
        "covered_sentences": sum(r["covered"] for r in results),
        "required_sentences": sum(r["required"] for r in results),
        "withheld": withheld,
        "queries": results,
    }


# Current results on the development questions, not targets. Tighten them when answers improve.
MIN_COMPLETE = 60
MAX_INCOMPLETE = 4
MAX_FALSE_ANSWERS = 9


def check_development(report, coverage):
    """Fail when answers get worse than the recorded development results."""
    if coverage["split"] != "development" or report["split"] != "development":
        raise ValueError("Expected development reports")
    if len(coverage["incomplete_answers"]) > MAX_INCOMPLETE:
        raise ValueError(f"More than {MAX_INCOMPLETE} answers omit required sentences: "
                         + ", ".join(coverage["incomplete_answers"]))
    if coverage["complete_with_exact_sources"] < MIN_COMPLETE:
        raise ValueError(f"Expected at least {MIN_COMPLETE} complete answers with exactly the labeled sources")
    if report["false_answers"] > MAX_FALSE_ANSWERS:
        raise ValueError(f"More than {MAX_FALSE_ANSWERS} unanswerable questions got an answer")
    if report["unverified_outputs"]:
        raise ValueError("The model returned malformed output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.report.read_text(encoding="utf-8"))), indent=2))
