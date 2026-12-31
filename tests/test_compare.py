from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from evaluation import compare
from evaluation.exam import parse_exam
from evaluation.luna import LunaError
from evaluation.retrieval import load_dataset
from policy_copilot.model_answers import SELECT


def totals(complete, false=0):
    return [{"complete": value, "false": false} for value in complete]


class Author:
    """Writes one valid question per topic and rejects the labels that a test names."""

    def __init__(self, name, reject=()):
        self.name, self.reject, self.requests = name, reject, []

    def complete(self, instruction, data, limit):
        self.requests.append((instruction, data))
        if instruction == compare.CHECK:
            return json.dumps([case["number"] for case in data["questions"]
                               if not any(word in case["question"] for word in self.reject)])
        topics = iter(data["topics"])
        cases = []
        for kind in (["yes"] * data["questions_with_answer"] + ["no"] * data["questions_without_answer"]):
            topic = next(topics)
            sentence = next(iter(compare.quotable(load_dataset(split="development")[0])[topic]))
            cases.append({"question": f"{self.name} {kind} about {topic} {len(self.requests)}?",
                          "required": {topic: [sentence]} if kind == "yes" else {}})
        return json.dumps({"questions": cases + [
            {"question": "Broken label?", "required": {"unknown": ["No."]}}, {"required": {}}, "text"]})


class RuleTests(unittest.TestCase):
    def test_a_weak_model_gets_no_exam(self):
        current = totals([61, 60, 62])
        self.assertIsNone(compare.screen(totals([58, 58, 58]), current))
        self.assertIn("fewer", compare.screen(totals([58, 57, 58]), current))
        self.assertIn("false", compare.screen(totals([70, 70, 70], false=1), current))

    def test_the_model_changes_only_for_a_clear_and_safe_lead(self):
        for new, current, change in (
                (totals([44, 45, 46]), totals([40, 40, 40]), True),
                (totals([44, 44, 46]), totals([40, 40, 40]), False),
                (totals([50, 50, 50], false=1), totals([40, 40, 40]), False),
                (totals([38, 38, 38]), totals([40, 40, 40], false=1), True)):
            self.assertEqual(compare.verdict(new, current)[0], change)

    def test_only_known_vendors_and_the_right_client(self):
        with self.assertRaises(compare.CompareError):
            compare.client("llama")
        with patch.object(compare, "Luna") as luna:
            compare.client("gpt-7-luna")
        luna.assert_called_once_with("gpt-7-luna", "low", 180)


class ExamWritingTests(unittest.TestCase):
    def test_two_authors_write_a_valid_exam_and_check_each_other(self):
        astra, opus = Author("Astra", reject=["#1"]), Author("Opus")
        with (tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()),
              patch.object(compare, "client", side_effect=lambda name, *_: astra if name.startswith("gpt") else opus)):
            path = compare.write_exam(Path(folder))
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            questions = json.loads(path.read_text())["questions"]
            _, labels, _ = parse_exam(path.read_bytes())
        self.assertEqual(len(labels["queries"]), 100)
        for prefix, name in (("a", "Astra"), ("c", "Opus")):
            half = [case for case in questions if case["id"].startswith(prefix)]
            self.assertEqual([len(half), sum(bool(case["required"]) for case in half)], [50, 25])
            self.assertTrue(all(case["question"].startswith(name) for case in half))
        self.assertFalse(any(case["id"].startswith("c") and "#1" in case["question"] for case in questions))
        self.assertNotEqual([case["id"] for case in questions], sorted(case["id"] for case in questions))
        rules = {rule["id"] for rule in astra.requests[0][1]["rules"]}
        limited = {passage["id"] for passage in json.loads(Path("data/retrieval_v2/corpus.json").read_text())["passages"]
                   if "allowed_roles" in passage}
        self.assertTrue(limited and rules.isdisjoint(limited))

    def test_authors_who_never_agree_or_reply_with_text_stop_the_comparison(self):
        for author, checker in ((Author("A"), Author("B", reject=["A"])),):
            corpus = load_dataset(split="development")[0]
            with redirect_stderr(io.StringIO()), self.assertRaises(compare.CompareError):
                compare.write_half(author, checker, corpus, set(), list(compare.quotable(corpus)))
        self.assertEqual(compare.parsed("Sorry", dict), {})
        self.assertEqual(compare.parsed("{}", list), [])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, HOME=self.home, CLAUDE_CODE_OAUTH_TOKEN="secret-token"))
        self.weak = set()
        self.enterContext(patch.object(compare, "client", side_effect=self.client))
        self.docker = self.enterContext(patch.object(compare.subprocess, "run", side_effect=self.search))

    def client(self, name, *_):
        if name in compare.AUTHORS.values():
            return Author(name)
        dataset = load_dataset(split="development")
        test = self

        class Model:
            def complete(self, instruction, data, limit):
                if instruction != SELECT:
                    return "YES"
                question = data["question"]
                needed = {**{q["question"]: q["relevant_ids"] for q in dataset[1]["queries"]}, **test.exam()}[question]
                if not needed or name in test.weak:
                    return "[]"
                required = test.sentences(question)
                return json.dumps([s["id"] for s in data["sentences"] if s["text"] in required])
        return Model()

    def exam(self):
        files = list(Path(self.home, "exam").glob("exam-*.json"))
        cases = json.loads(files[0].read_text())["questions"] if files else []
        return {case["question"]: list(case["required"]) for case in cases}

    def sentences(self, question):
        files = list(Path(self.home, "exam").glob("exam-*.json"))
        for case in json.loads(files[0].read_text())["questions"] if files else []:
            if case["question"] == question:
                return {s for items in case["required"].values() for s in items}
        labels = load_dataset(split="development")[1]["queries"]
        key = next(q["id"] for q in labels if q["question"] == question)
        needed = json.loads(Path("data/retrieval_v2/required_sentences.json").read_text())[key]
        return {s for items in needed.values() for s in items}

    def search(self, command, **options):
        self.assertNotIn("CLAUDE_CODE_OAUTH_TOKEN", options["env"])
        if "build" in command:
            out = b""
        elif "evaluation.retrieval" in command:
            rows = [{"question": q["question"], "top_five": q["relevant_ids"] or ["riverglass/card/v1#1"]}
                    for q in load_dataset(split="development")[1]["queries"]]
            out = json.dumps({"dense": {"queries": rows}, "dense_reranked": {"queries": rows}}).encode()
        else:
            cases = json.loads(Path(options["env"]["POLICY_EXAM_FILE"]).read_text())["questions"]
            found = {case["id"]: list(case["required"]) or ["riverglass/card/v1#1"] for case in cases}
            out = json.dumps({"found": {k: {"dense_top_five": v, "reranked_top_five": v} for k, v in found.items()}}).encode()
        return subprocess.CompletedProcess(command, 0, out)

    def run_compare(self, *arguments):
        shown = io.StringIO()
        with redirect_stdout(shown), redirect_stderr(shown):
            try:
                compare.main([*arguments])
                code = 0
            except SystemExit as stop:
                code = stop.code
        return code, shown.getvalue()

    def test_a_weak_model_stops_after_the_development_questions(self):
        self.weak = {"gpt-7-luna"}
        code, output = self.run_compare("gpt-7-luna")
        self.assertEqual(code, 0)
        self.assertIn("Keep gpt-6-luna. No exam for gpt-7-luna", output)
        self.assertEqual(list(Path(self.home, "exam").iterdir()), [])

    def test_a_good_model_takes_a_new_exam_and_only_totals_are_shown(self):
        code, output = self.run_compare("gpt-7-luna")
        self.assertEqual(code, 0, output)
        self.assertIn("gpt-7-luna: complete 50, 50, 50 of 50, false 0, 0, 0 of 50", output)
        self.assertIn("gpt-7-luna on the questions of claude-opus-5-6: 25.0 of 25", output)
        self.assertIn("Keep gpt-6-luna: the new model gave +0.0", output)
        for question in self.exam():
            self.assertNotIn(question, output)
        self.assertNotIn("secret-token", output)
        result = json.loads(Path(self.home, "exam", "results.jsonl").read_text())
        self.assertFalse(result["change"])

        # After a failure the same exam is used again, without the first two steps.
        self.weak = {"gpt-6-luna"}
        exam = next(Path(self.home, "exam").glob("exam-*.json"))
        code, output = self.run_compare("gpt-7-luna", "--exam", str(exam))
        self.assertIn("Change to gpt-7-luna: the new model gave +50.0", output)
        self.assertNotIn("Development", output)

    def test_a_failed_run_stops_the_others_and_says_why(self):
        lock, calls = threading.Lock(), []

        class Failing:
            def complete(self, *_):
                with lock:
                    calls.append(1)
                raise LunaError("Codex failed. Check ChatGPT usage limits.")
        with patch.object(compare, "client", return_value=Failing()):
            code, output = self.run_compare("gpt-7-luna")
        self.assertEqual(code, 1)
        self.assertIn("Check ChatGPT usage limits", output)
        self.assertLessEqual(len(calls), 6)

    def test_unknown_errors_do_not_show_their_text(self):
        with patch.object(compare, "ask", side_effect=ValueError("a hidden question")):
            code, output = self.run_compare("gpt-7-luna")
        self.assertEqual(code, 1)
        self.assertIn("The comparison stopped: ValueError", output)
        self.assertNotIn("hidden", output)


if __name__ == "__main__":
    unittest.main()
