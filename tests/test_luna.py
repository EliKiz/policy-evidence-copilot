import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from policy_copilot.luna import Luna, LunaError, final_message


def finished(text):
    return json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": text}}) + (
        '\n{"type":"turn.completed"}\n'
    )


class LunaTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("policy_copilot.luna.shutil.which", return_value="/bin/codex"))
        self.cli = self.enterContext(patch("policy_copilot.luna.subprocess.run"))
        self.login = subprocess.CompletedProcess([], 0, "", "Logged in using ChatGPT\n")

    def test_only_stdin_carries_the_question_and_api_credentials_are_excluded(self):
        with patch.dict(os.environ, OPENAI_API_KEY="private", CODEX_API_KEY="private",
                        POLICY_EXAM_FILE="secret-file", OPENAI_BASE_URL="http://example.invalid"):
            self.cli.side_effect = [self.login, subprocess.CompletedProcess([], 0, finished("YES"), "")]
            self.assertEqual(Luna().complete("Decide", {"question": "hidden question"}, 6), "YES")
        login, turn = self.cli.call_args_list
        self.assertEqual(login.args[0][1:], ["login", "status"])
        for call in (login, turn):
            self.assertTrue({"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "POLICY_EXAM_FILE"}
                            .isdisjoint(call.kwargs["env"]))
            self.assertFalse(Path(call.kwargs["cwd"]).exists())
        args = turn.args[0]
        self.assertNotIn("hidden question", " ".join(args))
        self.assertEqual(turn.kwargs["input"], 'Decide\n\n{"question": "hidden question"}')
        self.assertEqual(args[-1], "-")
        self.assertEqual(args[args.index("--model") + 1], "gpt-6-luna")
        self.assertEqual(args[args.index("--sandbox") + 1], "read-only")
        self.assertEqual(args[args.index("--web-search") + 1], "disabled")
        self.assertIn('forced_login_method="chatgpt"', args)
        self.assertIn("--ephemeral", args)
        self.assertIn("--ignore-user-config", args)
        self.assertIn("--no-subagents", args)
        self.assertIn("shell_tool", args)

    def test_api_key_and_failed_logins_stop_before_sending_any_question(self):
        for code, message in ((0, "Logged in using an API key"), (1, "Logged in using ChatGPT")):
            self.cli.reset_mock()
            self.cli.return_value = subprocess.CompletedProcess([], code, "", message)
            with self.assertRaisesRegex(LunaError, "Sign in with ChatGPT"):
                Luna()
            self.cli.assert_called_once()

    def test_failures_do_not_leak_cli_output_or_count_as_refusals(self):
        for failure in (subprocess.CompletedProcess([], 1, "hidden", "hidden"),
                        subprocess.TimeoutExpired("hidden", 180), OSError("hidden")):
            self.cli.side_effect = [self.login, failure]
            with self.assertRaises(LunaError) as caught:
                Luna().complete("Select", {"question": "hidden"}, 6)
            self.assertNotIn("hidden", str(caught.exception))

    def test_tool_calls_failed_turns_and_partial_streams_are_not_answers(self):
        for output in ("", "hidden", finished("YES").splitlines()[0], finished("YES") + finished("NO"),
                       '{"type":"error","message":"hidden"}\n{"type":"turn.failed","error":{"message":"hidden"}}',
                       '{"type":"item.started","item":{"type":"command_execution"}}\n' + finished("YES")):
            with self.assertRaises(LunaError) as caught:
                final_message(output)
            self.assertNotIn("hidden", str(caught.exception))

    def test_a_reconnect_does_not_lose_the_answer(self):
        self.assertEqual(final_message('{"type":"error","message":"Reconnecting... 1/5"}\n' + finished("YES")), "YES")

    def test_only_the_https_fallback_is_an_accepted_error_item(self):
        def item(message):
            return json.dumps({"type": "item.completed", "item": {"type": "error", "message": message}}) + "\n"
        self.assertEqual(final_message(item("Falling back from WebSockets to HTTPS transport") + finished("YES")), "YES")
        with self.assertRaises(LunaError):
            final_message(item("Model metadata not found") + finished("YES"))

    def test_another_model_effort_and_timeout_reach_the_program(self):
        self.cli.side_effect = [self.login, subprocess.CompletedProcess([], 0, finished("YES"), "")]
        Luna("gpt-7-astra", "medium", 1200).complete("Write", {}, None)
        args, options = self.cli.call_args.args[0], self.cli.call_args.kwargs
        self.assertEqual([args[args.index(flag) + 1] for flag in ("--model", "--effort")], ["gpt-7-astra", "medium"])
        self.assertEqual(options["timeout"], 1200)

    def test_only_remove_code_fences_and_leave_model_errors_for_grading(self):
        self.assertEqual(final_message(finished("```json\n[2]\n```")), "[2]")
        self.assertEqual(final_message(finished("invalid answer")), "invalid answer")
