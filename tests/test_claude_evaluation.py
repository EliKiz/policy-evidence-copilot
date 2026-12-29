from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from evaluation import answers
from evaluation.claude import URL, ClaudeModel
from policy_copilot import model_answers


def reply(*blocks):
    body = {"content": list(blocks), "usage": {"input_tokens": 500, "output_tokens": 3}}
    return io.BytesIO(json.dumps(body).encode())


def failure(code):
    return HTTPError(URL, code, "", {}, io.BytesIO(b'{"error": {"message": "workspace limit"}}'))


YES = {"type": "text", "text": " YES\n"}


class ClaudeModelTests(unittest.TestCase):
    def setUp(self):
        for patcher in (patch.dict("os.environ", ANTHROPIC_API_KEY="test-key\n"),
                        patch("evaluation.claude.time.sleep"), patch("evaluation.claude.urlopen")):
            self.urlopen = patcher.start()
            self.addCleanup(patcher.stop)

    def test_sends_a_short_request_without_thinking_and_counts_tokens(self):
        self.urlopen.side_effect = [reply(YES), reply()]
        model = ClaudeModel("claude-haiku-5-5")
        self.assertEqual(model.complete("Rule", {"question": "é"}, 6), "YES")
        self.assertEqual(model.complete("Rule", {}, 6), "")
        request = self.urlopen.call_args_list[0].args[0]
        self.assertEqual(request.full_url, URL)
        self.assertEqual(request.get_header("X-api-key"), "test-key")
        self.assertEqual(json.loads(request.data), {
            "model": "claude-haiku-5-5", "max_tokens": 6, "thinking": {"type": "disabled"}, "system": "Rule",
            "messages": [{"role": "user", "content": '{"question": "é"}'}]})
        self.assertEqual(model.usage, {"calls": 2, "input_tokens": 1000, "output_tokens": 6})

    def test_retries_temporary_errors_only(self):
        self.urlopen.side_effect = [failure(429), failure(529), URLError("reset"), reply(YES)]
        self.assertEqual(ClaudeModel("m").complete("Rule", {}, 6), "YES")
        for errors, calls in (([failure(400)], 1), ([failure(529) for _ in range(5)], 5)):
            self.urlopen.reset_mock()
            self.urlopen.side_effect = errors
            with self.subTest(calls=calls), self.assertRaisesRegex(RuntimeError, "workspace limit"):
                ClaudeModel("m").complete("Rule", {}, 6)
            self.assertEqual(self.urlopen.call_count, calls)

    def test_needs_a_key(self):
        with patch.dict("os.environ", ANTHROPIC_API_KEY=""), self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
            ClaudeModel("m")

    def test_report_names_claude_and_its_usage(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(answers, "PolicyQA") as qa:
            qa.return_value.answer = Mock(return_value={"status": "abstained", "citations": []})
            path = Path(folder) / "report.json"
            with redirect_stdout(io.StringIO()):
                answers.main(["--claude", "claude-haiku-5-5", "--split", "held-out", "--output", str(path)])
            report = json.loads(path.read_text())
        self.assertIsInstance(qa.call_args.kwargs["model"], ClaudeModel)
        self.assertEqual(report["model"], {"name": "claude-haiku-5-5"})
        self.assertEqual(report["usage"]["calls"], 0)

    def test_pipeline_uses_the_given_model_instead_of_the_local_server(self):
        with patch.multiple(model_answers, DenseRetriever=Mock(), MiniLMEncoder=Mock(), MiniLMReranker=Mock(),
                            ServerModel=Mock()):
            model = Mock()
            self.assertIs(model_answers.PolicyQA([], model=model).model, model)
            model_answers.ServerModel.assert_not_called()
            self.assertIs(model_answers.PolicyQA([]).model, model_answers.ServerModel.return_value)


if __name__ == "__main__":
    unittest.main()
