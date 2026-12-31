"""Use the local Codex CLI with ChatGPT sign-in for the personal workspace and the exam."""

import json
import os
import re
import shutil
import subprocess
import tempfile


class LunaError(RuntimeError):
    """A safe error for the caller. Never include CLI output or a prompt."""


class Luna:
    name = "gpt-6-luna"

    def __init__(self, name=name, effort="low", timeout=180):
        self.name, self.effort, self.timeout = name, effort, timeout
        self.program = shutil.which("codex")
        if not self.program:
            raise LunaError("Install the Codex CLI and sign in with ChatGPT.")
        # Keep the local sign-in. Exclude API keys, provider overrides and the exam path.
        self.env = {key: os.environ[key] for key in ("HOME", "PATH", "CODEX_HOME", "TMPDIR", "LANG")
                    if key in os.environ}
        with tempfile.TemporaryDirectory() as folder:
            login = self.run(["login", "status"], folder, None)
        if login.returncode or "Logged in using ChatGPT" not in (login.stdout + login.stderr).splitlines():
            raise LunaError("Sign in with ChatGPT using codex login. API key login is not supported.")

    def run(self, args, folder, prompt):
        try:
            return subprocess.run(
                [self.program, *args], input=prompt, capture_output=True, encoding="utf-8",
                cwd=folder, env=self.env, timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            raise LunaError("Codex timed out.") from None
        except (OSError, UnicodeError):
            raise LunaError("Could not run Codex. Check codex login status and the CLI version.") from None

    def complete(self, instruction, data, limit):
        # As with Claude Code, let the CLI finish and score malformed replies unchanged.
        prompt = instruction + "\n\n" + json.dumps(data, ensure_ascii=False)
        with tempfile.TemporaryDirectory() as folder:
            args = [
                "exec", "--model", self.name, "--effort", self.effort, "--json", "--ephemeral",
                "--ignore-user-config", "--skip-git-repo-check", "--sandbox", "read-only",
                "--no-read-memories", "--no-subagents", "--web-search", "disabled",
                "-c", 'forced_login_method="chatgpt"', "-c", 'approval_policy="never"',
                "-c", "project_doc_max_bytes=0", "-c", 'history.persistence="none"',
                "-c", f"sqlite_home={json.dumps(folder)}",
                "-c", f"log_dir={json.dumps(folder)}",
            ]
            for feature in ("shell_tool", "apps", "plugins", "hooks", "browser_use", "computer_use", "shell_snapshot"):
                args.extend(["--disable", feature])
            done = self.run([*args, "-"], folder, prompt)
        if done.returncode:
            raise LunaError("Codex failed. Check ChatGPT usage limits, Luna access and the CLI version.")
        return final_message(done.stdout)


def final_message(output):
    """Accept only a completed text turn. Never grade tool output or a CLI failure."""
    messages = []
    try:
        events = [json.loads(line) for line in output.splitlines() if line.strip()]
        for event in events:
            kind = event["type"]
            # Codex reports each reconnect as an error and goes on. A turn that really fails has no "turn.completed".
            if kind in ("thread.started", "turn.started", "turn.completed", "error"):
                continue
            item = event["item"]
            # A network without WebSockets: Codex says so and answers over HTTPS.
            if item["type"] == "error" and str(item.get("message")).startswith("Falling back from WebSockets"):
                continue
            if kind not in ("item.started", "item.updated", "item.completed") or item["type"] not in (
                "reasoning", "agent_message"
            ):
                raise LunaError("Unexpected Codex event. Update the Codex CLI if the model is new.")
            if kind == "item.completed" and item["type"] == "agent_message":
                messages.append(item["text"])
        if events[-1]["type"] == "turn.completed" and len(messages) == 1 and isinstance(messages[0], str):
            return re.sub(r"^```\w*\s*(.*?)\s*```$", r"\1", messages[0].strip(), flags=re.S)
    except (ValueError, KeyError, IndexError, TypeError):
        pass
    raise LunaError("Codex did not return one completed message.")
