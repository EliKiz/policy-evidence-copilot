"""Run the closed exam: hidden questions kept outside the repository. Prints totals, never questions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import fmean
import sys

from evaluation.answers import correct_refusal, evaluate_answers
from evaluation.claude import ClaudeCode, ClaudeError, SavedSearch
from evaluation.coverage import audit, sentences
from policy_copilot.luna import Luna, LunaError
from evaluation.metrics import ranking_metrics
from evaluation.retrieval import has_nonempty_strings, load_dataset, original_ids
from policy_copilot.dense_retrieval import DenseRetriever, MiniLMEncoder
from policy_copilot.model_answers import PolicyQA
from policy_copilot.reranking import MiniLMReranker, rerank_hits
from policy_copilot.validity import today, validity


class ExamFormatError(ValueError):
    """A validation message safe to display without exposing question text."""


def parse_exam(raw: bytes):
    """Return the corpus, questions and required sentences, or list every problem by question ID."""
    corpus, development = load_dataset(split="development")
    _, held_out = load_dataset(split="held-out")
    text = raw.decode("utf-8-sig")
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

    texts = quotable(corpus)
    known = {passage["id"] for passage in corpus["passages"]}
    seen = public_questions(development, held_out)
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
        problems += [f"{key}: {problem}" for problem in label_problems(case, texts, known, seen)]
        ids.add(key)
        seen.add(normalize(case["question"]))
        queries.append({"id": key, "question": case["question"], "relevant_ids": list(needed)})
        required[key] = needed
    if problems:
        raise ExamFormatError("\n".join(problems))
    if len({bool(query["relevant_ids"]) for query in queries}) < 2:
        raise ExamFormatError("The exam needs questions with and without an answer")
    return corpus, {"version": corpus["version"], "split": "exam", "queries": queries}, required


def quotable(corpus):
    """Sentences by passage ID that a question may need: in force, readable by everyone and not a copy."""
    day = today()
    texts = {}
    for passage in corpus["passages"]:
        start, end = validity(passage)
        if "duplicate_of" not in passage and start <= day <= end:
            texts[passage["id"]] = sentences(passage["text"])
    return texts


def public_questions(*datasets):
    return {normalize(query["question"]) for dataset in datasets for query in dataset["queries"]}


def label_problems(case, texts, known, seen):
    """Problems of one question, without its text."""
    problems = []
    if normalize(case["question"]) in seen:
        problems.append("the question repeats an earlier or a public one")
    for source, items in case["required"].items():
        if source not in texts:
            problems.append(f"{source} is a copy or not in force" if source in known else "a passage ID is unknown")
        elif (not isinstance(items, list) or not items or any(not isinstance(i, str) for i in items)
              or not set(items) <= texts[source]):
            problems.append(f"the sentences for {source} must be complete and word for word")
    return problems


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
            passed = correct_refusal(row)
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


def search(passages, queries):
    """Find passages as the product does. The result names questions by ID only."""
    retriever, reranker, found = DenseRetriever(passages, MiniLMEncoder()), MiniLMReranker(), {}
    for query in progress(queries):
        candidates = retriever.search(query["question"], k=20)
        ranked = rerank_hits(query["question"], candidates, reranker)
        found[query["id"]] = {"dense_top_five": [hit.source for hit in candidates[:5]],
                              "reranked_top_five": [hit.source for hit in ranked[:5]]}
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exam", type=Path)
    parser.add_argument("--check", action="store_true", help="only check the file, without a model")
    parser.add_argument("--failed", action="store_true", help="also print the IDs of failed questions")
    parser.add_argument("--search", action="store_true", help="only search, and print passage IDs for --claude or --luna")
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument("--claude", metavar="PROGRAM", help="ask Claude Code using --search results on stdin")
    provider.add_argument("--luna", action="store_true", help="ask GPT-6 Luna using --search results on stdin")
    parser.add_argument("--model", help="model for --claude (default claude-haiku-5-5)")
    parser.add_argument("--runs", type=int, default=1, help="repeat the exam: answers can vary")
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs needs at least 1")
    if args.model and not args.claude:
        parser.error("--model requires --claude")
    # Traces would store the hidden questions where a coding agent can read them.
    os.environ.pop("LANGFUSE_PUBLIC_KEY", None)
    try:
        raw = args.exam.read_bytes()
        dataset = parse_exam(raw)
        corpus, labels, _ = dataset
        digest = hashlib.sha256(raw).hexdigest()[:12]
        with_answer = sum(bool(query["relevant_ids"]) for query in labels["queries"])
        summary = f"Exam {digest}: {with_answer} questions with an answer, {len(labels['queries']) - with_answer} without"
        if args.search:
            print(json.dumps({"exam": digest, "found": search(corpus["passages"], labels["queries"])}))
            return
        print(summary)
        if args.check:
            return
        if args.claude or args.luna:
            saved = json.loads(sys.stdin.read() or "{}")
            if saved.get("exam") != digest:
                raise ExamFormatError("The search results are missing or belong to another exam file")
            model_name = Luna.name if args.luna else (args.model or "claude-haiku-5-5")
            model = Luna() if args.luna else ClaudeCode(args.claude, model_name)
            qa = SavedSearch(corpus["passages"], {query["question"]: saved["found"][query["id"]]
                                                  for query in labels["queries"]}, model)
        else:
            qa = PolicyQA(corpus["passages"])
        for number in range(1, args.runs + 1):
            report = evaluate_answers({**labels, "queries": progress(labels["queries"])}, qa, original_ids(corpus))
            if args.claude or args.luna:
                report["model"] = {"name": model_name}
            totals, failed = grade(report, dataset)
            if args.runs > 1:
                print(f"\nRun {number} of {args.runs}")
            for name, value in totals.items():
                print(f"{name}: {value}")
            if args.failed:
                print("Failed:", ", ".join(failed) or "none")
    except (ExamFormatError, ClaudeError, LunaError) as error:
        parser.exit(1, f"{error}\n")
    except Exception as error:
        # Other messages could quote a question.
        parser.exit(1, f"The exam stopped: {type(error).__name__}\n")


if __name__ == "__main__":
    main()
