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
from evaluation.retrieval import load_dataset
from policy_copilot.luna import LunaError
from policy_copilot.model_answers import SELECT


def totals(complete, *false):
    """One run per number. Each further argument lists the false answers of one run."""
    return [{"complete": value, "false": len(ids), "false_ids": ids}
            for value, ids in zip(complete, [*false, [], [], []])]


class Author:
    """Writes one valid question per topic and rejects the labels that a test names."""

    def __init__(self, name, reject=()):
        self.name, self.reject, self.requests = name, reject, []

    def complete(self, instruction, data, limit):
        if not data:
            return "YES"
        self.requests.append((instruction, data))
        if instruction == compare.CHECK:
            return json.dumps({"right": [case["number"] for case in data["questions"]
                                         if not any(word in case["question"] for word in self.reject)]})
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
        self.assertIn("false", compare.screen(totals([70, 70, 70], ["q1"]), current))
        # Exactly the margin, where rounded averages would reject the model.
        self.assertIsNone(compare.screen(totals([62, 62, 61]), totals([65, 65, 64])))

    def test_the_model_changes_only_for_a_clear_and_safe_lead(self):
        for new, current, change in (
                (totals([44, 45, 46]), totals([40, 40, 40]), True),
                (totals([44, 44, 46]), totals([40, 40, 40]), False),
                (totals([33, 33, 32]), totals([28, 28, 27]), True),  # Exactly +5, below it with rounded averages.
                (totals([50, 50, 50], ["a1"]), totals([40, 40, 40]), False),
                (totals([40, 40, 40]), totals([40, 40, 40], ["a1"], ["a1"]), True),
                (totals([40, 40, 40]), totals([40, 40, 40], ["a1"], ["a2"]), False),
                (totals([39, 40, 40]), totals([40, 40, 40], ["a1"], ["a1"]), False),
                (totals([0, 0, 0]), totals([50, 50, 50], ["a1"], ["a1"]), False)):
            self.assertEqual(compare.verdict(new, current)[0], change, (new, current))

    def test_only_known_vendors_and_the_right_client(self):
        with self.assertRaises(compare.CompareError):
            compare.client("llama")
        with patch.object(compare, "Luna") as luna:
            compare.client("gpt-7-luna")
        luna.assert_called_once_with("gpt-7-luna", "low", 180)
        with patch.object(compare, "ClaudeCode") as claude, patch.object(compare.shutil, "which", return_value=__file__):
            compare.client("claude-opus-5-6", "medium", 1200)
        claude.assert_called_once_with(__file__, "claude-opus-5-6", "medium", 1200)

    def test_an_author_does_not_take_its_own_exam(self):
        self.assertEqual(compare.authors_for(["gpt-7-luna", "gpt-6-luna"]), {"a": "gpt-6.3-astra", "c": "claude-opus-5-6"})
        self.assertEqual(compare.authors_for(["claude-opus-5-6", "gpt-6-luna"])["c"], "claude-sonnet-5-6")
        with self.assertRaisesRegex(compare.CompareError, "write exams"):
            compare.authors_for(["claude-opus-5-6", "claude-sonnet-5-6"])

    def test_a_gpt_model_is_asked_again_after_a_failure(self):
        class Model:
            name, replies = "gpt", [LunaError("once"), "YES"]

            def complete(self, *_):
                reply = self.replies.pop(0)
                if isinstance(reply, Exception):
                    raise reply
                return reply
        with patch.object(compare.STOP, "wait", return_value=False) as pause:
            self.assertEqual(compare.Patient(Model()).complete("", {}, 6), "YES")
        pause.assert_called_once_with(10)
        Model.replies = [LunaError("twice")]
        with patch.object(compare.STOP, "wait", return_value=True), self.assertRaises(LunaError):
            compare.Patient(Model()).complete("", {}, 6)

    def test_reads_json_with_a_sentence_around_it(self):
        self.assertEqual(compare.parsed('Question [2] is doubtful.\n{"right": [1, 3]} Done.', "right"), [1, 3])
        for text in ("Sorry", "[2]", "[1, 3] I rejected [2].", '{"wrong": [2]}', '{"right": [1]} {"wrong": [2]}', '{"right": 1}'):
            self.assertIsNone(compare.parsed(text, "right"), text)


class ExamWritingTests(unittest.TestCase):
    def setUp(self):
        compare.STOP.clear()
        self.addCleanup(compare.STOP.clear)
        self.corpus = load_dataset(split="development")[0]

    def write_half(self, author, checker, kept=None, save=lambda: None):
        with redirect_stderr(io.StringIO()):
            return compare.write_half(author, checker, self.corpus, ["Public?"], set(),
                                      list(compare.quotable(self.corpus)), [] if kept is None else kept, save)

    def test_two_authors_write_a_valid_exam_and_check_each_other(self):
        astra, opus = Author("Astra", reject=["#1"]), Author("Opus")
        with (tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()),
              patch.object(compare, "client", side_effect=lambda name, *_: astra if name.startswith("gpt") else opus) as client):
            path = compare.write_exam(Path(folder), compare.authors_for([]))
            self.assertEqual({call.args for call in client.call_args_list},
                             {("gpt-6.3-astra", "medium", 1200), ("claude-opus-5-6", "medium", 1200)})
            self.assertEqual(list(Path(folder).iterdir()), [path])
            questions = json.loads(path.read_text())["questions"]
            _, labels, _ = parse_exam(path.read_bytes())
        self.assertEqual(len(labels["queries"]), 100)
        for prefix, name in (("a", "Astra"), ("c", "Opus")):
            half = [case for case in questions if case["id"].startswith(prefix)]
            self.assertEqual([len(half), sum(bool(case["required"]) for case in half)], [50, 25])
            self.assertTrue(all(case["question"].startswith(name) for case in half))
        self.assertFalse(any(case["id"].startswith("c") and "#1" in case["question"] for case in questions))
        self.assertNotEqual([case["id"] for case in questions], sorted(case["id"] for case in questions))
        self.assertGreater(len(astra.requests[0][1]["earlier_questions"]), 150)
        rules = {rule["id"] for rule in astra.requests[0][1]["rules"]}
        limited = {passage["id"] for passage in json.loads(Path("data/retrieval_v2/corpus.json").read_text())["passages"]
                   if "allowed_roles" in passage}
        self.assertTrue(limited and rules.isdisjoint(limited))

    def test_authors_who_never_agree_or_reply_with_text_stop_the_comparison(self):
        with self.assertRaisesRegex(compare.CompareError, "did not agree"):
            self.write_half(Author("A"), Author("B", reject=["A"]))
        text = Author("B")
        text.complete = lambda *_: "Sorry"
        for author, checker in ((text, Author("A")), (Author("A"), text)):
            with self.assertRaisesRegex(compare.CompareError, "did not return the JSON"):
                self.write_half(author, checker)

    def test_confirmed_questions_survive_a_failure_of_the_other_author(self):
        first, broken = Author("Opus"), Author("Astra")
        saved = threading.Event()

        def write_until_the_other_fails(*request):
            if request[0] == compare.WRITE and first.requests:
                saved.set()  # The first batch is confirmed.
                compare.STOP.wait(5)
            return Author.complete(first, *request)

        def fail(*request):
            if request[0] == compare.WRITE:
                saved.wait(5)
                raise LunaError("Limit")
            return Author.complete(broken, *request)
        first.complete, broken.complete = write_until_the_other_fails, fail
        with (tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()),
              patch.object(compare, "client", side_effect=lambda name, *_: broken if name.startswith("gpt") else first)):
            folder = Path(folder)
            with self.assertRaisesRegex(LunaError, "Limit"):
                compare.write_exam(folder, compare.authors_for([]))
            draft = (folder / "draft.json").read_text()
            kept = json.loads(draft)["halves"]["c"]
            self.assertTrue(0 < len(kept) < 50)
            compare.STOP.clear()
            del broken.complete, first.complete
            path = compare.write_exam(folder, compare.authors_for([]))
            questions = {case["question"] for case in json.loads(path.read_text())["questions"]}
            self.assertTrue({case["question"] for case in kept} <= questions)
            self.assertFalse((folder / "draft.json").exists())
            # Opus has written and checked questions of the draft, so it cannot be compared on them.
            (folder / "draft.json").write_text(draft)
            first.name = "Sonnet"
            path = compare.write_exam(folder, compare.authors_for(["claude-opus-5-6"]))
            questions = {case["question"] for case in json.loads(path.read_text())["questions"]}
            self.assertFalse({case["question"] for case in kept} & questions)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, HOME=self.home, CLAUDE_CODE_OAUTH_TOKEN="secret-token"))
        self.weak, self.chatty = set(), set()
        self.enterContext(patch.object(compare, "client", side_effect=self.client))
        self.docker = self.enterContext(patch.object(compare.subprocess, "run", side_effect=self.search))

    def client(self, name, *_):
        if any(name in pair for pair in compare.AUTHORS.values()):
            return Author(name)
        dataset = load_dataset(split="development")
        test = self

        class Model:
            def complete(self, instruction, data, limit):
                if instruction != SELECT:
                    return "YES"
                if name in test.chatty:
                    return "Sorry, no."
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
            self.assertTrue(Path(options["env"]["POLICY_EXAM_FILE"]).stat().st_mode & stat.S_IROTH)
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
        self.assertIn("gpt-7-luna on the questions written by Claude: 25.0 of 25", output)
        self.assertIn("Keep gpt-6-luna: the new model gave +0.0", output)
        for question in self.exam():
            self.assertNotIn(question, output)
        self.assertNotIn("secret-token", output)
        result = json.loads(Path(self.home, "exam", "results.jsonl").read_text())
        self.assertFalse(result["change"])
        self.assertEqual(stat.S_IMODE(Path(self.home, "exam").stat().st_mode), 0o700)

        # After a failure the same exam is used again, without the first two steps.
        self.weak = {"gpt-6-luna"}
        exam = next(Path(self.home, "exam").glob("exam-*.json"))
        code, output = self.run_compare("gpt-7-luna", "--exam", str(exam))
        self.assertIn("Change to gpt-7-luna: the new model gave +50.0", output)
        self.assertNotIn("Development", output)
        self.chatty = {"gpt-7-luna"}
        self.assertIn("unreadable 100, 100, 100", self.run_compare("gpt-7-luna", "--exam", str(exam))[1])
        self.assertIn("claude-opus-5-6 wrote questions", self.run_compare("claude-opus-5-6", "--exam", str(exam))[1])
        with patch.object(compare, "ask", side_effect=KeyboardInterrupt):
            code, output = self.run_compare("gpt-7-luna", "--exam", str(exam))
        self.assertEqual(code, 130)
        self.assertIn(f"add: --exam {exam.resolve()}", output)
        self.assertIn("does not exist", self.run_compare("gpt-7-luna", "--exam", "missing.json")[1])

    def test_ctrl_c_stops_every_thread(self):
        with patch.object(compare, "wait", side_effect=KeyboardInterrupt):
            code, output = self.run_compare("gpt-7-luna")
        self.assertEqual(code, 130)
        self.assertTrue(compare.STOP.is_set())
        self.assertIn("Confirmed exam questions are kept", output)

    def test_missing_docker_is_named(self):
        self.docker.side_effect = FileNotFoundError
        self.assertIn("Install and start Docker", self.run_compare("gpt-7-luna")[1])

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
