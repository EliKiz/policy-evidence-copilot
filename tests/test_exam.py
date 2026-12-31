from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import answers, exam
from evaluation.retrieval import load_dataset
from policy_copilot.lexical import Hit
from policy_copilot.model_answers import SELECT

SOURCE = "riverglass/card/v1#2"
SECRET = "Where does the zebra keep its card"


class ExamTests(unittest.TestCase):
    def setUp(self):
        corpus, _ = load_dataset(split="development")
        self.passages = {p["id"]: p for p in corpus["passages"]}
        self.sentences = sorted(exam.sentences(self.passages[SOURCE]["text"]))
        self.questions = [
            {"id": "x1", "question": SECRET + "?", "required": {SOURCE: self.sentences}},
            {"id": "x2", "question": SECRET + " at night?", "required": {}},
        ]

    def run_exam(self, *flags, answers=None, content=None):
        """Run the command with a stub answer pipeline and return the exit code and all output."""
        class QA:
            def __init__(self, passages):
                self.tracing = "LANGFUSE_PUBLIC_KEY" in os.environ
                outer.assertFalse(self.tracing)

            def answer(self, question, **_):
                return dict(answers[question])

        outer, output, code = self, io.StringIO(), 0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "exam.json"
            path.write_text(json.dumps({"questions": self.questions}) if content is None else content)
            with (patch.object(exam, "PolicyQA", QA), patch.dict(os.environ, {"LANGFUSE_PUBLIC_KEY": "pk"}),
                  redirect_stdout(output), redirect_stderr(output)):
                try:
                    exam.main([str(path), *flags])
                except SystemExit as error:
                    code = error.code
        self.assertNotIn("zebra", output.getvalue())
        return code, output.getvalue()

    def answered(self):
        text = self.passages[SOURCE]["text"]
        return {"status": "answered", "answer": f"{text} [{SOURCE}]",
                "citations": [{"source": SOURCE, "quote": text}], "dense_top_five": [SOURCE], "reranked_top_five": [SOURCE]}

    def refused(self, ranked=()):
        return {"status": "abstained", "reason": "model_reported_unknown", "answer": "No", "citations": [],
                "dense_top_five": list(ranked), "reranked_top_five": list(ranked)}

    def test_public_smoke_controls_are_present_and_graded(self):
        raw = (Path(__file__).resolve().parents[1] / "docs/exam-example.json").read_bytes()
        _, labels, required = exam.parse_exam(raw)
        cases = {item["id"]: item for item in labels["queries"]}
        self.assertEqual(set(cases), {"x01", "x02", "x03"})
        self.assertEqual(cases["x02"]["relevant_ids"], [])
        self.assertEqual(cases["x03"]["relevant_ids"], [SOURCE])
        self.assertEqual(required["x01"], required["x03"])
        self.assertTrue(required["x03"][SOURCE])
        answers = {row["question"]: self.refused() for row in cases.values()}
        for reply, failed in [(self.answered(), "x01"), (self.refused(), "x01, x03")]:
            answers[cases["x03"]["question"]] = reply
            code, output = self.run_exam("--failed", content=raw.decode(), answers=answers)
            self.assertEqual(code, 0)
            self.assertIn("Failed: " + failed, output.splitlines())

    def test_prints_totals_without_questions(self):
        first, second = (q["question"] for q in self.questions)
        code, output = self.run_exam("--failed", answers={first: self.answered(), second: self.refused()})
        self.assertEqual(code, 0)
        self.assertIn("Search found every needed rule: 1 of 1", output)
        self.assertIn("Complete answers with exact sources: 1 of 1", output)
        self.assertIn("False answers: 0 of 1", output)
        self.assertIn("Failed: none", output)

        code, output = self.run_exam("--failed", answers={first: self.refused(), second: self.answered()})
        self.assertIn("Search found every needed rule: 0 of 1", output)
        self.assertIn("Complete answers with exact sources: 0 of 1", output)
        self.assertIn("Answerable questions without an answer: 1 of 1", output)
        self.assertIn("False answers: 1 of 1", output)
        self.assertIn("Failed: x1, x2", output)

    def test_exam_and_trace_scores_agree_on_refusals(self):
        first, second = (q["question"] for q in self.questions)
        for status, passed in [("answered", False), ("abstained", True), ("rejected", True), ("unverified", False)]:
            with self.subTest(status=status):
                reply = self.answered() if status == "answered" else {**self.refused(), "status": status}
                code, output = self.run_exam("--failed", answers={first: self.answered(), second: reply})
                self.assertEqual(code, 0)
                self.assertIn("Failed: none" if passed else "Failed: x2", output)
                if status == "unverified":
                    self.assertIn("Malformed model output: 1", output)
                report = {"queries": [{**reply, "id": "x2", "trace_id": "trace"}]}
                with patch.object(answers, "audit", return_value={"queries": []}), patch.object(answers.tracing, "score") as score:
                    answers.send_scores(report)
                    score.assert_called_once_with("trace", "correct refusal", passed)

    def test_retrieval_scores_count_partial_hits_and_exclude_unanswerable_questions(self):
        first, second = (q["question"] for q in self.questions)
        other = "riverglass/identity/v1#2"
        self.questions[0]["required"][other] = sorted(exam.sentences(self.passages[other]["text"]))
        self.questions.append({"id": "x3", "question": "Another zebra?", "required": {SOURCE: self.sentences}})
        copy = next(p["id"] for p in self.passages.values() if p.get("duplicate_of") == SOURCE)
        code, output = self.run_exam(answers={
            first: {**self.refused([copy, other]), "dense_top_five": [SOURCE, copy]},
            second: self.refused([SOURCE]),
            "Another zebra?": {**self.refused([SOURCE]), "dense_top_five": []},
        })
        self.assertEqual(code, 0)
        self.assertIn("Dense Hit@5: 50.0%", output)
        self.assertIn("Dense Recall@5: 25.0%", output)
        self.assertIn("Reranked Hit@5: 100.0%", output)
        self.assertIn("Reranked Recall@5: 100.0%", output)
        self.assertIn("Search found every needed rule: 2 of 2", output)

    def test_grades_like_the_development_evaluation(self):
        first, second = (q["question"] for q in self.questions)
        text, partial = self.passages[SOURCE]["text"], self.answered()
        partial["answer"] = f"{self.sentences[0]} [{SOURCE}]"
        extra = self.answered()
        other = self.passages["riverglass/identity/v1#2"]
        extra["answer"] += f"\n{other['text']} [{other['id']}]"
        extra["citations"].append({"source": other["id"], "quote": other["text"]})
        copy_id = next(p["id"] for p in self.passages.values() if p.get("duplicate_of") == SOURCE)
        copy = {"status": "answered", "answer": f"{text} [{copy_id}]",
                "citations": [{"source": copy_id, "quote": text}], "dense_top_five": [copy_id], "reranked_top_five": [copy_id]}
        broken = {**self.refused([SOURCE]), "status": "unverified", "reason": "invalid_model_output"}
        for name, answer, complete, omitted, malformed in [
            ("partial", partial, 0, 1, 0), ("extra source", extra, 0, 0, 0),
            ("copy", copy, 1, 0, 0), ("malformed", broken, 0, 0, 1),
        ]:
            with self.subTest(name):
                _, output = self.run_exam("--failed", answers={first: answer, second: self.refused()})
                self.assertIn("Search found every needed rule: 1 of 1", output)
                self.assertIn(f"Complete answers with exact sources: {complete} of 1", output)
                self.assertIn(f"Answers that omit a needed sentence: {omitted} of 1", output)
                self.assertIn(f"Malformed model output: {malformed}", output)
                self.assertIn("Failed: none" if complete else "Failed: x1", output)

    def test_pipeline_errors_never_echo_questions(self):
        for error_type in (ValueError, RuntimeError, OSError):
            with self.subTest(error=error_type), patch.object(
                exam, "evaluate_answers", side_effect=error_type(SECRET)
            ):
                code, output = self.run_exam("--failed")
                self.assertEqual(code, 1)
                self.assertIn(f"The exam stopped: {error_type.__name__}", output)

    def test_an_unexpected_error_hides_its_message(self):
        code, output = self.run_exam(answers={})  # The stub raises KeyError with the question.
        self.assertEqual(code, 1)
        self.assertIn("The exam stopped: KeyError", output)

    def test_claude_answers_from_a_search_that_names_questions_by_id_only(self):
        first, second = (q["question"] for q in self.questions)
        hits = [Hit(SOURCE, self.passages[SOURCE]["text"], 1.0)]
        with (patch.object(exam, "MiniLMEncoder"), patch.object(exam, "MiniLMReranker"),
              patch.object(exam, "DenseRetriever") as retriever, patch.object(exam, "rerank_hits", return_value=hits)):
            retriever.return_value.search.return_value = hits
            code, output = self.run_exam("--search")
        self.assertEqual(code, 0)
        saved = output.splitlines()[-1]
        self.assertEqual(json.loads(saved)["found"]["x1"], {"dense_top_five": [SOURCE], "reranked_top_five": [SOURCE]})

        def complete(instruction, data, limit):
            if instruction != SELECT:
                return "YES"
            return json.dumps([item["id"] for item in data["sentences"]] if data["question"] == first else [])

        with patch.object(exam, "ClaudeCode") as claude:
            claude.return_value.complete.side_effect = complete
            with patch("sys.stdin", io.StringIO(saved)):
                code, output = self.run_exam("--claude", "program", "--runs", "2")
            self.assertEqual(code, 0)
            self.assertIn("Run 2 of 2", output)
            self.assertEqual(output.count("Model: claude-haiku-5-5"), 2)
            self.assertEqual(output.count("Complete answers with exact sources: 1 of 1"), 2)
            self.assertEqual(output.count("False answers: 0 of 1"), 2)
            for content in ("", saved.replace('"exam": "', '"exam": "0')):
                with patch("sys.stdin", io.StringIO(content)):
                    code, output = self.run_exam("--claude", "program")
                self.assertEqual(code, 1)
                self.assertIn("belong to another exam file", output)
            claude.return_value.complete.side_effect = exam.ClaudeError("Claude Code failed with API error 401")
            with patch("sys.stdin", io.StringIO(saved)):
                self.assertIn("API error 401", self.run_exam("--claude", "program")[1])

    def test_luna_reuses_one_search_and_grades_three_independent_runs(self):
        ranks = {"dense_top_five": [SOURCE], "reranked_top_five": [SOURCE]}
        saved = {"exam": hashlib.sha256(json.dumps({"questions": self.questions}).encode()).hexdigest()[:12],
                 "found": {"x1": ranks, "x2": ranks}}
        with (patch.object(exam.Luna, "__init__", return_value=None),
              patch.object(exam.Luna, "complete") as complete,
              patch.object(exam, "ClaudeCode") as claude,
              patch.object(exam, "search") as search,
              patch("sys.stdin", io.StringIO(json.dumps(saved)))):
            complete.side_effect = [json.dumps(list(range(1, len(self.sentences) + 1))), "YES", "[]"] * 3
            code, output = self.run_exam("--luna", "--runs", "3")
            self.assertEqual(code, 0)
            self.assertIn("Run 3 of 3", output)
            self.assertEqual(output.count("Model: gpt-6-luna"), 3)
            self.assertEqual(output.count("Complete answers with exact sources: 1 of 1"), 3)
            self.assertEqual(output.count("False answers: 0 of 1"), 3)
            self.assertEqual(complete.call_count, 9)
            search.assert_not_called()
            claude.assert_not_called()

    def test_luna_requires_a_matching_exam_before_login(self):
        with patch.object(exam, "Luna") as luna, patch("sys.stdin", io.StringIO('{"exam": "other"}')):
            code, output = self.run_exam("--luna")
            self.assertEqual(code, 1)
            self.assertIn("belong to another exam file", output)
            luna.assert_not_called()

    def test_check_fingerprints_the_exact_bytes_it_validated(self):
        content = "\ufeff" + json.dumps({"questions": self.questions}) + "  "
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        original_open = Path.open
        reads = []

        def track_reads(path, mode="r", *args, **kwargs):
            if path.name == "exam.json" and "r" in mode:
                reads.append(path)
            return original_open(path, mode, *args, **kwargs)

        with patch.object(Path, "open", track_reads):
            code, output = self.run_exam("--check", content=content)
        self.assertEqual(len(reads), 1)
        self.assertEqual(code, 0)
        self.assertIn(f"Exam {digest}:", output)

    def test_check_needs_no_model(self):
        code, output = self.run_exam("--check")
        self.assertEqual(code, 0)
        self.assertIn("1 questions with an answer, 1 without", output)

    def test_reports_every_problem_by_id(self):
        public, held_out = (load_dataset(split=split)[1]["queries"][0]["question"]
                            for split in ("development", "held-out"))
        copy = next(p for p in self.passages.values() if "duplicate_of" in p)
        expired = next(p for p in self.passages.values() if "valid_to" in p)
        self.questions += [
            {"id": "x2", "question": "Zebra again?", "required": {}},
            {"id": "x3", "question": public.upper(), "required": {}},
            {"id": "x4", "question": "Zebra copy?", "required": {copy["id"]: list(exam.sentences(copy["text"]))}},
            {"id": "x5", "question": "Zebra old?", "required": {expired["id"]: list(exam.sentences(expired["text"]))}},
            {"id": "x6", "question": "Zebra part?", "required": {SOURCE: [self.sentences[0][:-5]]}},
            {"id": "x7", "question": "Zebra empty?", "required": {SOURCE: []}},
            {"id": "x8", "question": held_out, "required": {}},
            {"id": "x9", "question": "Zebra swapped?", "required": {"The zebra rule.": [SOURCE]}},
            {"question": "Zebra without ID?", "required": {}},
            {"id": "The zebra question?", "question": "Zebra as ID?", "required": {}},
            {"id": "x12", "required": {}},
        ]
        code, output = self.run_exam("--check")
        self.assertEqual(code, 1)
        self.assertEqual([line.split(":")[0] for line in output.splitlines()],
                         ["x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9"]
                         + [f"Entry {n} needs a short id, a question and a required object" for n in (11, 12, 13)])

    def test_refuses_unusable_files(self):
        for content in ("", "[]", '{"questions": []}', '{"questions": "zebra"}', '{"zebra'):
            with self.subTest(content=content):
                self.assertEqual(self.run_exam("--check", content=content)[0], 1)
        self.questions.pop()
        self.assertEqual(self.run_exam("--check")[0], 1)


if __name__ == "__main__":
    unittest.main()
