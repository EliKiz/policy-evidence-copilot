"""Decide whether a new Claude or GPT model should replace the current one.

    python3 -m evaluation.compare gpt-7-luna

1. Both models answer the public development questions. A weak model stops here.
2. Two authors from different vendors write a new exam, half each, and check each other's labels.
3. Both models take the exam. The rule for a change is fixed below, before any result is known.

Needs Python 3.11 or later, Docker for the search, the Codex CLI with ChatGPT sign-in and a Claude Code token.
The exam and the totals stay in ~/exam. Only totals are printed. See docs/exam.md.
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime
import json
import os
from pathlib import Path
import random
import re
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
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot.luna import Luna, LunaError


CURRENT = "gpt-6-luna"  # Change it when the comparison says so.
# The prefix of a question ID names its author. The second one writes when the first takes the exam itself.
AUTHORS = {"a": ("gpt-6.3-astra", "gpt-6-sol"), "c": ("claude-opus-5-6", "claude-sonnet-5-6")}
RUNS = 3
HALF = 25  # Questions with an answer from each author, and as many without.
BATCH = 10
MAX_BATCHES = 12
SCREEN_MARGIN = 3  # On the 73 development questions, run-to-run noise of the average.
MIN_LEAD = 5  # On the 50 exam questions with an answer.

RUN = ("run", "--rm", "-T", "--no-deps")
STOP = threading.Event()  # Set after a failure or Ctrl-C: no thread starts another call.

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


class Patient:
    """Ask a GPT model again after a failure. Claude Code does this itself."""

    def __init__(self, model):
        self.model, self.name = model, model.name

    def complete(self, instruction, data, limit):
        for seconds in (10, 60, None):
            try:
                return self.model.complete(instruction, data, limit)
            except LunaError:
                if seconds is None or STOP.wait(seconds):
                    raise


def client(name, effort="low", timeout=180):
    if name.startswith("claude-"):
        program = shutil.which("claude") or str(Path.home() / ".local/bin/claude")
        if not Path(program).is_file():
            raise CompareError("Install Claude Code.")
        model = ClaudeCode(program, name, effort, timeout)
        model.wait = STOP.wait
        return model
    if name.startswith("gpt-"):
        return Patient(Luna(name, effort, timeout))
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
    try:
        done = subprocess.run(["docker", "compose", "--profile", "exam", *args], cwd=ROOT, stdout=subprocess.PIPE,
                              env={**env, "POLICY_EXAM_FILE": str(exam)})
    except FileNotFoundError:
        raise CompareError("Install and start Docker.") from None
    if done.returncode:
        raise CompareError("The search failed. Is Docker running?")
    return done.stdout


def together(jobs):
    """Run {key: function} at the same time and return {key: result}. The first failure stops the rest."""
    def run(function):
        try:
            return function()
        except BaseException:
            STOP.set()
            raise

    with ThreadPoolExecutor(len(jobs)) as pool:
        running = {key: pool.submit(run, function) for key, function in jobs.items()}
        try:
            wait(running.values())
        except KeyboardInterrupt:
            STOP.set()
            print("\nStopping after the calls in progress.", file=sys.stderr)
            raise
    errors = [job.exception() for job in running.values() if job.exception()]
    if errors:
        # Name the real failure, not the runs that it stopped.
        raise next((error for error in errors if str(error) != "Stopped."), errors[0])
    return {key: job.result() for key, job in running.items()}


def ask(names, dataset, found):
    """Ask every model all questions RUNS times, all runs at once. Return {name: [report]}."""
    corpus, labels = dataset[:2]
    total, done = len(names) * RUNS * len(labels["queries"]), []

    def queries():
        for query in labels["queries"]:
            if STOP.is_set():
                raise CompareError("Stopped.")
            yield query
            done.append(1)
            print(f"\r{len(done)} of {total}", end="", file=sys.stderr, flush=True)

    def run(name):
        qa = SavedSearch(corpus["passages"], found, client(name))
        report = evaluate_answers({**labels, "queries": queries()}, qa, original_ids(corpus))
        return {**report, "model": {"name": name}}

    reports = together({(name, number): lambda name=name: run(name) for name in names for number in range(RUNS)})
    print(file=sys.stderr)
    return {name: [reports[name, number] for number in range(RUNS)] for name in names}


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
            "false_ids": [row["id"] for row in rows if not row["relevant_ids"] and row["status"] == "answered"],
            "unanswerable": sum(not row["relevant_ids"] for row in rows),
            "unreadable": sum(row["status"] == "unverified" for row in rows),
        })
    return runs


def average(runs, field):
    return fmean(run[field] for run in runs)


def show(name, runs):
    def each(field):
        return ", ".join(str(run[field]) for run in runs)
    print(f"{name}: complete {each('complete')} of {runs[0]['answerable']}, "
          f"false {each('false')} of {runs[0]['unanswerable']}, refused although answerable {each('refused')}, "
          f"unreadable {each('unreadable')}")


def lead(new, current):
    """Complete answers more than the current model, over all runs. Whole numbers, so the limits are exact."""
    return sum(run["complete"] for run in new) - sum(run["complete"] for run in current)


def screen(new, current):
    """Return why the new model is not worth an exam, or None."""
    if any(run["false"] for run in new):
        return "it gave false answers"
    if lead(new, current) < -SCREEN_MARGIN * len(new):
        return f"it gave over {SCREEN_MARGIN} complete answers fewer on average"
    return None


def verdict(new, current):
    """Return whether to change the model, and why."""
    if any(run["false"] for run in new):
        return False, "the new model gave false answers"
    ahead = lead(new, current)
    # One false answer can be chance or a wrong label. The same one twice is a weakness.
    repeated = [key for key, runs in Counter(key for run in current for key in run["false_ids"]).items() if runs > 1]
    if repeated and ahead >= 0:
        return True, "the current model repeated a false answer, and the new one is not behind"
    return (ahead >= MIN_LEAD * len(new),
            f"the new model gave {ahead / len(new):+.1f} complete answers on average, a change needs +{MIN_LEAD}")


def parsed(text, kind):
    """Read JSON of this kind, also with a sentence around it. Return None if there is none."""
    opening, closing = ("{", "}") if kind is dict else ("[", "]")
    end = text.rfind(closing) + 1
    for candidate in (text, text[text.find(opening):end], text[text.rfind(opening):end]):
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, kind):
            return value
    return None


def write_half(author, checker, corpus, public, seen, topics, kept, save):
    """Fill kept with HALF questions with an answer and HALF without, all confirmed by the checker."""
    texts, known = quotable(corpus), {passage["id"] for passage in corpus["passages"]}
    rules = [{"id": passage["id"], "text": passage["text"]} for passage in corpus["passages"] if passage["id"] in texts]
    unreadable = 0
    for number in range(MAX_BATCHES + 1):
        need = {kind: HALF - sum(bool(case["required"]) == kind for case in kept) for kind in (True, False)}
        print(f"{author.name}: {len(kept)} of {2 * HALF} questions confirmed", file=sys.stderr)
        if not any(need.values()):
            return kept
        if number == MAX_BATCHES:
            raise CompareError(f"{author.name} and {checker.name} did not agree on enough questions.")
        if unreadable == 3:
            raise CompareError(f"{author.name} or {checker.name} did not return the JSON it was asked for.")
        if STOP.is_set():
            raise CompareError("Stopped.")
        with_answer = min(need[True], max(BATCH // 2, BATCH - need[False]))
        reply = parsed(author.complete(WRITE, {
            "rules": rules, "questions_with_answer": with_answer,
            "questions_without_answer": min(need[False], BATCH - with_answer),
            "topics": [topics[(number * BATCH + i) % len(topics)] for i in range(BATCH)],
            "earlier_questions": public + [case["question"] for case in kept],
        }, None), dict)
        cases = reply.get("questions") if reply else None
        if not isinstance(cases, list):
            unreadable += 1
            continue
        cases = [case for case in cases if isinstance(case, dict) and isinstance(case.get("question"), str)
                 and case["question"].strip() and isinstance(case.get("required"), dict)
                 and not label_problems(case, texts, known, seen)]
        if not cases:
            continue
        if STOP.is_set():
            raise CompareError("Stopped.")
        right = parsed(checker.complete(CHECK, {"rules": rules, "questions": [
            {"number": i, "question": case["question"], "required": case["required"]} for i, case in enumerate(cases, 1)
        ]}, None), list)
        if right is None:
            unreadable += 1
            continue
        for i, case in enumerate(cases, 1):
            kind = bool(case["required"])
            if i in right and need[kind] and normalize(case["question"]) not in seen:
                seen.add(normalize(case["question"]))
                need[kind] -= 1
                kept.append({"question": case["question"], "required": case["required"]})
        save()


def authors_for(names):
    """An author must not take its own exam, so its stand-in from the same vendor writes instead."""
    if any(set(pair) <= set(names) for pair in AUTHORS.values()):
        raise CompareError("Both models write exams, so nobody can write one for them. Add another author to AUTHORS.")
    return {prefix: next(author for author in pair if author not in names) for prefix, pair in AUTHORS.items()}


def write_exam(folder, authors):
    corpus, development = load_dataset(split="development")
    held_out = load_dataset(split="held-out")[1]
    seen = public_questions(development, held_out)
    public = [query["question"] for query in development["queries"] + held_out["queries"]]
    chance = random.SystemRandom()
    topics = list(quotable(corpus))
    chance.shuffle(topics)
    # Confirmed questions survive a failure. The next start goes on from them.
    draft, lock = folder / "draft.json", threading.Lock()
    halves = json.loads(draft.read_text(encoding="utf-8")) if draft.exists() else {}
    halves = {prefix: halves.get(author, []) for prefix, author in authors.items()}
    seen |= {normalize(case["question"]) for cases in halves.values() for case in cases}

    def save():
        with lock:
            # Replace the draft in one step, so a stop cannot leave half a file.
            part = draft.with_suffix(".part")
            part.write_text(json.dumps({authors[prefix]: cases for prefix, cases in halves.items()},
                                       ensure_ascii=False), encoding="utf-8")
            part.replace(draft)

    writers = {prefix: client(name, "medium", 1200) for prefix, name in authors.items()}
    # Different topics, so the halves do not repeat each other.
    together({prefix: lambda prefix=prefix, other=other, start=start: write_half(
        writers[prefix], writers[other], corpus, public, seen, topics[start::2], halves[prefix], save)
        for start, (prefix, other) in enumerate((("a", "c"), ("c", "a")))})
    questions = [{"id": f"{prefix}{number:02}", **case} for prefix, cases in halves.items()
                 for number, case in enumerate(cases, 1)]
    chance.shuffle(questions)
    path = folder / f"exam-{datetime.now():%Y-%m-%d-%H%M%S}.json"
    path.write_text(json.dumps({"authors": list(authors.values()), "questions": questions}, indent=2,
                               ensure_ascii=False), encoding="utf-8")
    draft.unlink()
    return path


def compare(new, current, exam, folder):
    names = [new, current]
    if exam is None:
        authors = authors_for(names)
    else:
        parse_exam(exam.read_bytes())
        authors = {}
        for name in names:
            if name in json.loads(exam.read_bytes()).get("authors", ()):
                raise CompareError(f"{name} wrote questions of this exam. Start without --exam.")
    compose("build", "exam")
    print("Checking that every model answers.", file=sys.stderr)
    everyone = dict.fromkeys([*names, *authors.values()])
    # A rejected token or a model without access stops here, not after the first step.
    together({name: lambda name=name: client(name).complete("Return only YES.", {}, 6) for name in everyone})
    if exam is None:
        print("\n1. Development questions")
        dataset = load_dataset(split="development")
        saved = json.loads(compose(*RUN, "--entrypoint", "python", "exam", "-m", "evaluation.retrieval",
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
        exam = write_exam(folder, authors)
        print(f"Saved as {exam}")
    try:
        take_exam(names, exam, folder)
    except BaseException:
        print(f"\nThe exam is complete. To go on with it, add: --exam {exam}", file=sys.stderr)
        raise


def take_exam(names, exam, folder):
    print("\n3. Exam")
    dataset = parse_exam(exam.read_bytes())
    by_id = json.loads(compose(*RUN, "exam", "--search", exam=exam))["found"]
    found = {query["question"]: by_id[query["id"]] for query in dataset[1]["queries"]}
    reports = ask(names, dataset, found)
    totals = {name: count(reports[name], dataset) for name in names}
    for name in names:
        show(name, totals[name])
    # The first letter of a question ID names the vendor of its author.
    for prefix, vendor in (("a", "GPT"), ("c", "Claude")):
        for name in names:
            half = count(reports[name], dataset, prefix)
            if half[0]["answerable"]:
                print(f"  {name} on the questions written by {vendor}: {average(half, 'complete'):.1f} "
                      f"of {half[0]['answerable']} complete on average")
    new, current = names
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
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or later")
    if args.exam:
        args.exam = args.exam.expanduser().resolve()
        if not args.exam.is_file():
            parser.error("The file in --exam does not exist")
    folder = Path.home() / "exam"
    STOP.clear()
    os.environ["LANGFUSE_PUBLIC_KEY"] = ""  # Traces would keep the questions.
    os.environ["PATH"] += os.pathsep + CODEX  # The ChatGPT app brings its own Codex CLI.
    try:
        # The folder is private. The files in it stay readable for the search container, which has another user.
        folder.mkdir(exist_ok=True)
        folder.chmod(0o700)
        if "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ and sys.stdin.isatty():
            os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = read_token()
        print("Close other coding agents on this computer until the end: they could read the exam.")
        compare(args.new, args.current, args.exam, folder)
    except (CompareError, ClaudeError, LunaError, ExamFormatError) as error:
        parser.exit(1, f"\n{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nStopped. Confirmed exam questions are kept.\n")
    except Exception as error:
        # Other messages could quote a question.
        parser.exit(1, f"\nThe comparison stopped: {type(error).__name__}\n")


if __name__ == "__main__":
    main()
