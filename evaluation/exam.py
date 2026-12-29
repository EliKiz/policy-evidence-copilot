"""Run the closed exam: hidden questions kept outside the repository. Prints totals, never questions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import fmean
import sys

from evaluation.answers import evaluate_answers
from evaluation.coverage import audit, sentences
from evaluation.metrics import ranking_metrics
from evaluation.retrieval import has_nonempty_strings, load_dataset, original_ids
from policy_copilot.model_answers import PolicyQA
from policy_copilot.validity import today, validity


class ExamFormatError(ValueError):
    """A validation message safe to display without exposing question text."""


def load_exam(path):
    """Return the corpus, questions and required sentences, or list every problem by question ID."""
    corpus, development = load_dataset(split="development")
    _, held_out = load_dataset(split="held-out")
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ExamFormatError("The exam file is empty. With Compose, name it in POLICY_EXAM_FILE")
    try:
        cases = json.loads(text)["questions"]
    except json.JSONDecodeError as error:
        raise ExamFormatError(f"The exam file is not valid JSON, see line {error.lineno}") from None
    except (KeyError, TypeError):
        raise ExamFormatError('The exam file needs a "questions" list') from None
    if not isinstance(cases, list) or not cases:
        raise ExamFormatError("The exam has no questions")

    day = today()
    texts = {}
    for passage in corpus["passages"]:
        start, end = validity(passage)
        if "duplicate_of" not in passage and start <= day <= end:
            texts[passage["id"]] = sentences(passage["text"])
    seen = {normalize(q["question"]) for q in development["queries"] + held_out["queries"]}
    ids, problems, queries, required = set(), [], [], {}
    for number, case in enumerate(cases, 1):
        # Messages repeat IDs, so an ID must be too short to be a question.
        if (not has_nonempty_strings(case, ("id", "question")) or not isinstance(case.get("required"), dict)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,12}", case["id"])):
            problems.append(f"Entry {number} needs a short id, a question and a required object")
            continue
        key, needed = case["id"], case["required"]
        if key in ids:
            problems.append(f"{key}: the ID is used twice")
        if normalize(case["question"]) in seen:
            problems.append(f"{key}: the question repeats an earlier or a public one")
        for source, items in needed.items():
            if source not in texts:
                known = any(source == passage["id"] for passage in corpus["passages"])
                problems.append(f"{key}: {source if known else 'a passage ID'} is "
                                + ("a copy or not in force" if known else "unknown"))
            elif (not isinstance(items, list) or not items or any(not isinstance(i, str) for i in items)
                  or not set(items) <= texts[source]):
                problems.append(f"{key}: the sentences for {source} must be complete and word for word")
        ids.add(key)
        seen.add(normalize(case["question"]))
        queries.append({"id": key, "question": case["question"], "relevant_ids": list(needed)})
        required[key] = needed
    if problems:
        raise ExamFormatError("\n".join(problems))
    if len({bool(query["relevant_ids"]) for query in queries}) < 2:
        raise ExamFormatError("The exam needs questions with and without an answer")
    return corpus, {"version": corpus["version"], "split": "exam", "queries": queries}, required


def normalize(question):
    return " ".join(question.lower().split()).rstrip("?. ")


def progress(queries):
    for number, query in enumerate(queries, 1):
        yield query
        print(f"\r{number} of {len(queries)}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)


def grade(report, dataset):
    """Return the totals and the IDs of failed questions."""
    originals = original_ids(dataset[0])
    coverage = audit(report, dataset)
    complete = {row["id"] for row in coverage["queries"] if not row["missing"] and row["exact_sources"]}
    scores = {"Dense": [], "Reranked": []}
    failed = []
    for row in report["queries"]:
        if row["relevant_ids"]:
            for stage, field in (("Dense", "dense_top_five"), ("Reranked", "reranked_top_five")):
                ranked = [originals[source] for source in row[field][:5]]
                scores[stage].append(ranking_metrics(ranked, row["relevant_ids"]))
            passed = row["id"] in complete
        else:
            passed = row["status"] != "answered"
        if not passed:
            failed.append(row["id"])
    answerable, unanswerable = report["answerable"], report["unanswerable"]
    totals = {"Model": report["model"]["name"]}
    for stage, rows in scores.items():
        totals[f"{stage} Hit@5"] = f"{fmean(row['hit_at_5'] for row in rows):.1%}"
        totals[f"{stage} Recall@5"] = f"{fmean(row['recall_at_5'] for row in rows):.1%}"
    found = sum(row["recall_at_5"] == 1 for row in scores["Reranked"])
    return {
        **totals,
        "Search found every needed rule": f"{found} of {answerable}",
        "Complete answers with exact sources": f"{len(complete)} of {answerable}",
        "Answers that omit a needed sentence": f"{len(coverage['incomplete_answers'])} of {answerable}",
        "Answerable questions without an answer": f"{answerable - report['answered']} of {answerable}",
        "False answers": f"{report['false_answers']} of {unanswerable}",
        "Malformed model output": str(report["unverified_outputs"]),
    }, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exam", type=Path)
    parser.add_argument("--check", action="store_true", help="only check the file, without a model")
    parser.add_argument("--failed", action="store_true", help="also print the IDs of failed questions")
    args = parser.parse_args(argv)
    # Traces would store the hidden questions where a coding agent can read them.
    os.environ.pop("LANGFUSE_PUBLIC_KEY", None)
    try:
        dataset = load_exam(args.exam)
        corpus, labels, _ = dataset
        digest = hashlib.sha256(args.exam.read_bytes()).hexdigest()[:12]
        with_answer = sum(bool(query["relevant_ids"]) for query in labels["queries"])
        print(f"Exam {digest}: {with_answer} questions with an answer, {len(labels['queries']) - with_answer} without")
        if args.check:
            return
        qa = PolicyQA(corpus["passages"])
        report = evaluate_answers({**labels, "queries": progress(labels["queries"])}, qa, original_ids(corpus))
        totals, failed = grade(report, dataset)
    except ExamFormatError as error:
        parser.exit(1, f"{error}\n")
    except Exception as error:
        # Other messages could quote a question.
        parser.exit(1, f"The exam stopped: {type(error).__name__}\n")
    for name, value in totals.items():
        print(f"{name}: {value}")
    if args.failed:
        print("Failed:", ", ".join(failed) or "none")


if __name__ == "__main__":
    main()
