"""Decide whether a new Claude or GPT model should replace the current one.

    python3 -m evaluation.compare gpt-7-luna

1. Both models answer the public development questions. A weak model stops here.
2. Two authors from different vendors write a new exam, half each, and check each other's labels.
3. Both models take the exam. The rule for a change is fixed below, before any result is known.

Needs Docker for the search, the Codex CLI with ChatGPT sign-in and a Claude Code token.
The exam and the totals stay in ~/exam. Only totals are printed. See docs/exam.md.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
from statistics import fmean
import subprocess
import sys
import termios
import threading

from evaluation.answers import evaluate_answers
from evaluation.claude import ClaudeCode, ClaudeError, SavedSearch
from evaluation.coverage import audit
from evaluation.exam import ExamFormatError, label_problems, normalize, parse_exam, public_questions, quotable
from evaluation.luna import Luna, LunaError
from evaluation.retrieval import load_dataset, original_ids


CURRENT = "gpt-6-luna"  # Change it when the comparison says so.
AUTHORS = {"a": "gpt-6.3-astra", "c": "claude-opus-5-6"}  # The prefix of a question ID names its author.
RUNS = 3
HALF = 25  # Questions with an answer from each author, and as many without.
BATCH = 10
MAX_BATCHES = 12
SCREEN_MARGIN = 3  # On the 73 development questions, run-to-run noise of the average.
MIN_LEAD = 5  # On the 50 exam questions with an answer.

ROOT = Path(__file__).resolve().parents[1]
CODEX = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS"

WRITE = """You write questions for a closed exam. It tests a system that answers questions from the rules of a fictional bank. The system may only quote sentences from the rules, and it must refuse when they do not answer the question.
The input holds all rules, the number of questions to write of each kind, topics and earlier questions.

All questions:
- Write in English as a customer or a branch employee would. Vary length, tone and wording, and do not copy phrases from the rules.
- Base each question on a different one of the topics. Do not repeat an earlier question in other words.
- Do not include personal data.

Questions with an answer:
- About one in five should need sentences from two different rules.
- If two rules state the same fact, choose another question.
- List every sentence that the answer needs and no other sentence. Copy each one whole and word for word, from its first word to its final punctuation mark.

Questions without an answer:
- Stay close to a real rule: ask for an amount, a deadline or a condition that it leaves out, or for something that only another product has.
- Read all rules first. If one could reasonably count as an answer, even "no" or "not decided yet", choose another question.

Return only JSON in this form. An empty "required" object means that the rules do not answer the question.
{"questions": [{"question": "...", "required": {"rule id": ["Whole sentence."]}}, {"question": "...", "required": {}}]}"""

CHECK = """You check the labels of an exam. It tests a system that may only quote sentences from the rules of a fictional bank and must refuse when they do not answer the question.
The input holds all rules and questions. "required" lists the sentences that a complete answer needs. If it is empty, the author claims that no rule answers the question.
Compare every question with all rules and try to prove the label wrong. A label is wrong if:
- a listed sentence is not needed, or it is about another product, case or condition;
- the answer needs a sentence that is not listed;
- another rule answers the question as well;
- the list is empty although a rule answers the question, even with "no" or "not decided yet";
- the question can reasonably be read in two ways that lead to different labels.
Return only a JSON list with the numbers of the questions whose labels are right, for example [1, 3]."""


class CompareError(RuntimeError):
    """A message that is safe to print."""


def client(name, effort="low", timeout=180):
    if name.startswith("claude-"):
        program = shutil.which("claude") or str(Path.home() / ".local/bin/claude")
        if not Path(program).is_file():
            raise CompareError("Install Claude Code.")
        return ClaudeCode(program, name, effort, timeout)
    if name.startswith("gpt-"):
        return Luna(name, effort, timeout)
    raise CompareError("Name a Claude or a GPT model, such as claude-haiku-5-5 or gpt-6-luna.")


def read_token():
    """Read hidden lines until an empty one: a token copied from a narrow terminal has line breaks."""
    print("Paste the token from 'claude setup-token' (hidden) and press Enter twice: ", end="", flush=True)
    before = termios.tcgetattr(sys.stdin)
    hidden = [*before]
    hidden[3] &= ~termios.ECHO
    termios.tcsetattr(sys.stdin, termios.TCSANOW, hidden)
    try:
        return "".join(iter(lambda: sys.stdin.readline().strip(), ""))
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSANOW, before)
        print()


def compose(*args, exam=os.devnull):
    # The search container has the pip packages, so it never gets the token.
    env = {key: value for key, value in os.environ.items() if key != "CLAUDE_CODE_OAUTH_TOKEN"}
    done = subprocess.run(["docker", "compose", "--profile", "exam", *args], cwd=ROOT, stdout=subprocess.PIPE,
                          env={**env, "POLICY_EXAM_FILE": str(exam)})
    if done.returncode:
        raise CompareError("The search failed. Is Docker running?")
    return done.stdout


def ask(names, dataset, found):
    """Ask every model all questions RUNS times, all runs at once. Return {name: [report]}."""
    corpus, labels = dataset[:2]
    total, done, stop = len(names) * RUNS * len(labels["queries"]), [], threading.Event()

    def queries():
        for query in labels["queries"]:
            if stop.is_set():
                raise CompareError("Stopped because another run failed.")
            yield query
            done.append(1)
            print(f"\r{len(done)} of {total}", end="", file=sys.stderr, flush=True)

    def run(name):
        try:
            qa = SavedSearch(corpus["passages"], found, client(name))
            report = evaluate_answers({**labels, "queries": queries()}, qa, original_ids(corpus))
        except BaseException:
            stop.set()
            raise
        return {**report, "model": {"name": name}}

    with ThreadPoolExecutor(len(names) * RUNS) as pool:
        jobs = {name: [pool.submit(run, name) for _ in range(RUNS)] for name in names}
    print(file=sys.stderr)
    # Report the first real failure, not the runs that it stopped.
    errors = [job.exception() for runs in jobs.values() for job in runs if job.exception()]
    if errors:
        raise next((error for error in errors if not isinstance(error, CompareError)), errors[0])
    return {name: [job.result() for job in runs] for name, runs in jobs.items()}


def count(reports, dataset=None, author=""):
    """Totals of each run, for all questions or for those of one author."""
    runs = []
    for report in reports:
        coverage = audit(report, dataset)
        complete = [row["id"] for row in coverage["queries"] if not row["missing"] and row["exact_sources"]]
        rows = [row for row in report["queries"] if row["id"].startswith(author)]
        runs.append({
            "complete": sum(key.startswith(author) for key in complete),
            "answerable": sum(bool(row["relevant_ids"]) for row in rows),
            "refused": sum(bool(row["relevant_ids"]) and row["status"] != "answered" for row in rows),
            "false": sum(not row["relevant_ids"] and row["status"] == "answered" for row in rows),
            "unanswerable": sum(not row["relevant_ids"] for row in rows),
        })
    return runs


def average(runs, field):
    return fmean(run[field] for run in runs)


def show(name, runs):
    def each(field):
        return ", ".join(str(run[field]) for run in runs)
    print(f"{name}: complete {each('complete')} of {runs[0]['answerable']}, "
          f"false {each('false')} of {runs[0]['unanswerable']}, refused although answerable {each('refused')}")


def screen(new, current):
    """Return why the new model is not worth an exam, or None."""
    if any(run["false"] for run in new):
        return "it gave false answers"
    if average(new, "complete") < average(current, "complete") - SCREEN_MARGIN:
        return f"it gave over {SCREEN_MARGIN} complete answers fewer on average"
    return None


def verdict(new, current):
    """Return whether to change the model, and why."""
    if any(run["false"] for run in new):
        return False, "the new model gave false answers"
    if any(run["false"] for run in current):
        return True, "the current model gave false answers and the new one none"
    lead = average(new, "complete") - average(current, "complete")
    return lead >= MIN_LEAD, f"the new model gave {lead:+.1f} complete answers on average, a change needs +{MIN_LEAD}"


def parsed(text, kind):
    try:
        value = json.loads(text)
    except ValueError:
        return kind()
    return value if isinstance(value, kind) else kind()


def write_half(author, checker, corpus, seen, topics):
    """Return HALF questions with an answer and HALF without, all confirmed by the checker."""
    texts, known = quotable(corpus), {passage["id"] for passage in corpus["passages"]}
    rules = [{"id": passage["id"], "text": passage["text"]} for passage in corpus["passages"] if passage["id"] in texts]
    kept = {True: [], False: []}
    for number in range(MAX_BATCHES):
        need = {kind: HALF - len(cases) for kind, cases in kept.items()}
        if not any(need.values()):
            return kept[True] + kept[False]
        with_answer = min(need[True], max(BATCH // 2, BATCH - need[False]))
        reply = parsed(author.complete(WRITE, {
            "rules": rules, "questions_with_answer": with_answer,
            "questions_without_answer": min(need[False], BATCH - with_answer),
            "topics": [topics[(number * BATCH + i) % len(topics)] for i in range(BATCH)],
            "earlier_questions": [case["question"] for cases in kept.values() for case in cases],
        }, None), dict).get("questions")
        cases = [case for case in reply if isinstance(case, dict) and isinstance(case.get("question"), str)
                 and case["question"].strip() and isinstance(case.get("required"), dict)
                 and not label_problems(case, texts, known, seen)] if isinstance(reply, list) else []
        right = parsed(checker.complete(CHECK, {"rules": rules, "questions": [
            {"number": i, "question": case["question"], "required": case["required"]} for i, case in enumerate(cases, 1)
        ]}, None), list) if cases else []
        for i, case in enumerate(cases, 1):
            kind = bool(case["required"])
            if i in right and len(kept[kind]) < HALF and normalize(case["question"]) not in seen:
                seen.add(normalize(case["question"]))
                kept[kind].append({"question": case["question"], "required": case["required"]})
        print(f"{author.name}: {len(kept[True])} and {len(kept[False])} of {HALF} questions confirmed", file=sys.stderr)
    if all(len(cases) == HALF for cases in kept.values()):
        return kept[True] + kept[False]
    raise CompareError(f"{author.name} and {checker.name} did not agree on enough questions.")


def write_exam(folder):
    corpus, development = load_dataset(split="development")
    seen = public_questions(development, load_dataset(split="held-out")[1])
    chance = random.SystemRandom()
    topics = list(quotable(corpus))
    chance.shuffle(topics)
    authors = {prefix: client(name, "medium", 1200) for prefix, name in AUTHORS.items()}
    with ThreadPoolExecutor(2) as pool:
        # Different topics, so the halves do not repeat each other.
        jobs = {prefix: pool.submit(write_half, authors[prefix], authors[other], corpus, seen, topics[start::2])
                for start, (prefix, other) in enumerate((("a", "c"), ("c", "a")))}
    questions = [{"id": f"{prefix}{number:02}", **case} for prefix, job in jobs.items()
                 for number, case in enumerate(job.result(), 1)]
    chance.shuffle(questions)
    path = folder / f"exam-{datetime.now():%Y-%m-%d-%H%M}.json"
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        json.dump({"questions": questions}, file, indent=2, ensure_ascii=False)
    return path


def compare(new, current, exam, folder):
    names = [new, current]
    for name in {*names, *(AUTHORS.values() if exam is None else ())}:
        client(name)  # A missing program, token or sign-in stops here, before any limits are used.
    compose("build", "exam")
    run = ("run", "--rm", "-T", "--no-deps")
    if exam is None:
        print("\n1. Development questions")
        dataset = load_dataset(split="development")
        saved = json.loads(compose(*run, "--entrypoint", "python", "exam", "-m", "evaluation.retrieval",
                                   "--retriever", "compare", "--rerank", "--split", "development"))
        found = {before["question"]: {"dense_top_five": before["top_five"], "reranked_top_five": after["top_five"]}
                 for before, after in zip(saved["dense"]["queries"], saved["dense_reranked"]["queries"], strict=True)}
        totals = {name: count(reports) for name, reports in ask(names, dataset, found).items()}
        for name in names:
            show(name, totals[name])
        reason = screen(totals[new], totals[current])
        if reason:
            print(f"\nKeep {current}. No exam for {new}: {reason}.")
            return
        print("\n2. New exam")
        exam = write_exam(folder)
        print(f"Saved as {exam}")
    print("\n3. Exam")
    dataset = parse_exam(exam.read_bytes())
    by_id = json.loads(compose(*run, "exam", "--search", exam=exam))["found"]
    found = {query["question"]: by_id[query["id"]] for query in dataset[1]["queries"]}
    reports = ask(names, dataset, found)
    totals = {name: count(reports[name], dataset) for name in names}
    for name in names:
        show(name, totals[name])
    for prefix, author in AUTHORS.items():
        for name in names:
            half = count(reports[name], dataset, prefix)
            if half[0]["answerable"]:
                print(f"  {name} on the questions of {author}: {average(half, 'complete'):.1f} "
                      f"of {half[0]['answerable']} complete on average")
    change, reason = verdict(totals[new], totals[current])
    print(f"\n{f'Change to {new}' if change else f'Keep {current}'}: {reason}.")
    with open(folder / "results.jsonl", "a", encoding="utf-8") as file:
        file.write(json.dumps({"exam": exam.name, "totals": totals, "change": change}) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new", help="for example claude-haiku-5-5 or gpt-6-luna")
    parser.add_argument("--current", default=CURRENT, help="model in use (default %(default)s)")
    parser.add_argument("--exam", type=Path, help="skip steps 1 and 2 and use this exam, to continue after a failure")
    args = parser.parse_args(argv)
    if args.new == args.current:
        parser.error("Name a model that is not in use")
    folder = Path.home() / "exam"
    os.environ["LANGFUSE_PUBLIC_KEY"] = ""  # Traces would keep the questions.
    os.environ["PATH"] += os.pathsep + CODEX  # The ChatGPT app brings its own Codex CLI.
    try:
        folder.mkdir(mode=0o700, exist_ok=True)
        if "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ and sys.stdin.isatty():
            os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = read_token()
        print("Close other coding agents on this computer until the end: they could read the exam.")
        compare(args.new, args.current, args.exam and args.exam.expanduser().resolve(), folder)
    except (CompareError, ClaudeError, LunaError, ExamFormatError) as error:
        parser.exit(1, f"\n{error}\n")
    except Exception as error:
        # Other messages could quote a question.
        parser.exit(1, f"\nThe comparison stopped: {type(error).__name__}\n")


if __name__ == "__main__":
    main()
