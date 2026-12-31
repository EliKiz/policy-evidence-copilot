from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from evaluation import claude
from evaluation.claude import ClaudeCode, ClaudeError
from evaluation.coverage import audit
from evaluation.retrieval import load_dataset
from policy_copilot.model_answers import SELECT


TOKEN = "test-token"


def reply(text, **fields):
    usage = {"input_tokens": 5, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 75, "output_tokens": 3}
    return subprocess.CompletedProcess([], 0, json.dumps({"is_error": False, "result": text, "usage": usage, **fields}), "")


class ClaudeCodeTests(unittest.TestCase):
    def setUp(self):
        for patcher in (patch.dict("os.environ", CLAUDE_CODE_OAUTH_TOKEN=TOKEN, OTHER_SECRET="hidden"),
                        patch("evaluation.claude.time.sleep", return_value=None), patch("evaluation.claude.subprocess.run")):
            self.run_cli = patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_program_gets_the_question_but_no_tools_and_no_other_secret(self):
        self.run_cli.side_effect = [reply(" YES\n"), reply("NO")]
        model = ClaudeCode("claude", "claude-haiku-5-5")
        self.assertEqual(model.complete("Rule", {"question": "é"}, 6), "YES")
        command, options = self.run_cli.call_args.args[0], self.run_cli.call_args.kwargs
        self.assertEqual(options["input"], '{"question": "é"}')
        self.assertEqual(command[command.index("--tools") + 1], "")
        self.assertEqual(command[command.index("--system-prompt") + 1], "Rule")
        self.assertNotIn(TOKEN, " ".join(command))
        self.assertEqual(set(options["env"]), {"PATH", "HOME", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_MAX_RETRIES",
                                               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"})
        self.assertEqual(options["cwd"], options["env"]["HOME"])
        model.complete("Rule", {}, 6)
        self.assertEqual(model.usage, {"calls": 2, "input_tokens": 200, "output_tokens": 6})

    def test_retries_and_never_shows_the_output(self):
        broken = subprocess.CompletedProcess([], 1, "", TOKEN)
        self.run_cli.side_effect = [reply(None), subprocess.TimeoutExpired("claude", 120), reply("YES")]
        self.assertEqual(ClaudeCode("claude", "m").complete("Rule", {}, 6), "YES")
        self.run_cli.side_effect = [reply(f"API Error: 401 {TOKEN}", is_error=True, api_error_status=401)]  # A rejected token is not retried.
        with self.assertRaises(RuntimeError) as caught:
            ClaudeCode("claude", "m").complete("Rule", {}, 6)
        self.assertEqual(str(caught.exception), "Claude Code failed with API error 401")
        self.run_cli.side_effect = [reply("Limit", is_error=True, api_error_status=429)] * 3
        with self.assertRaisesRegex(ClaudeError, "^Claude Code failed with API error 429$"):
            ClaudeCode("claude", "m").complete("Rule", {}, 6)
        self.run_cli.side_effect = [reply("Leak", is_error=True, api_error_status=TOKEN)] * 3
        with self.assertRaises(RuntimeError) as caught:
            ClaudeCode("claude", "m").complete("Rule", {}, 6)
        self.assertEqual(str(caught.exception), "Claude Code failed")

    def test_another_model_effort_and_timeout_reach_the_program(self):
        self.run_cli.side_effect = [reply("YES")]
        ClaudeCode("claude", "claude-opus-5-6", "medium", 1200).complete("Write", {}, None)
        command, options = self.run_cli.call_args.args[0], self.run_cli.call_args.kwargs
        self.assertEqual([command[command.index(flag) + 1] for flag in ("--model", "--effort")],
                         ["claude-opus-5-6", "medium"])
        self.assertEqual(options["timeout"], 1200)

    def test_a_caller_can_stop_the_attempts(self):
        self.run_cli.side_effect = [reply("Limit", is_error=True)]
        model = ClaudeCode("claude", "m")
        model.wait = lambda seconds: True
        with self.assertRaisesRegex(ClaudeError, "Stopped"):
            model.complete("Rule", {}, 6)

    def test_unwraps_a_code_block_and_keeps_other_malformed_outputs(self):
        outputs = ["```json\n[1, 2]\n```", "[]", "no", "YES, because", "[1]\n\nThe first one."]
        self.run_cli.side_effect = [reply(text) for text in outputs]
        model = ClaudeCode("claude", "m")
        self.assertEqual([model.complete("Rule", {}, 6) for _ in outputs], ["[1, 2]", *outputs[1:]])
        self.assertEqual(model.malformed, outputs[3:])

    def test_cleans_a_copied_token_and_needs_one(self):
        with patch.dict("os.environ", CLAUDE_CODE_OAUTH_TOKEN=f"export CLAUDE_CODE_OAUTH_TOKEN='{TOKEN}\n'"):
            self.assertEqual(ClaudeCode("claude", "m").token, TOKEN)
        with patch.dict("os.environ", CLAUDE_CODE_OAUTH_TOKEN=" "), self.assertRaises(ClaudeError):
            ClaudeCode("claude", "m")

    def test_answers_from_the_saved_passages_without_searching(self):
        corpus, labels = load_dataset(split="held-out")
        texts = {passage["id"]: passage["text"] for passage in corpus["passages"]}
        ranked = {"split": "held-out", "queries": [
            {"question": case["question"], "top_five": case["relevant_ids"]} for case in labels["queries"]]}
        saved = {"dense": ranked, "dense_reranked": ranked}

        def select_all(command, **options):
            data = json.loads(options["input"])
            if command[command.index("--system-prompt") + 1] == SELECT:
                self.assertTrue(any(data["sentences"][0]["text"] in text for text in texts.values()))
                return reply(json.dumps([item["id"] for item in data["sentences"]]))
            return reply("YES")

        self.run_cli.side_effect = select_all
        shown = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(shown), redirect_stderr(shown):
            source, output = Path(folder) / "saved.json", Path(folder) / "claude.json"
            source.write_text(json.dumps(saved))
            claude.main(["claude", "claude-haiku-5-5", str(source), str(output)])
            text = output.read_text()
        report = json.loads(text)
        self.assertEqual((report["model"], report["false_answers"]), ({"name": "claude-haiku-5-5"}, 0))
        self.assertEqual(audit(report)["complete_with_exact_sources"], report["answerable"])
        self.assertEqual(report["usage"]["calls"], 2 * report["answerable"])
        self.assertEqual(report["malformed_outputs"], [])
        self.assertNotIn(TOKEN, text + shown.getvalue())


if __name__ == "__main__":
    unittest.main()
