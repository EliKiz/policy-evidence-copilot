"""Answer the questions of a saved retrieval comparison with Claude, from the passages found there.

For the comparison in CI and the closed exam. The product never calls Claude.
"""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from evaluation.answers import evaluate_answers
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot.lexical import Hit
from policy_copilot.model_answers import answer_from_evidence, copy_groups


class ClaudeError(RuntimeError):
    """A failure of Claude Code. The message never contains its output."""


class ClaudeCode:
    """One Claude Code run without tools for each model call, paid by the subscription."""

    def __init__(self, program, name, effort="low", timeout=120):
        self.program, self.name, self.effort, self.timeout = program, name, effort, timeout
        # Accept a token copied with spaces or its export prefix, as the review workflow does.
        token = re.sub(r"^\s*(export\s+)?CLAUDE_CODE_OAUTH_TOKEN\s*=", "", os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", ""))
        self.token = re.sub(r"[\s'\"]", "", token)
        if not self.token:
            raise ClaudeError("Set CLAUDE_CODE_OAUTH_TOKEN")
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        self.malformed = []
        self.wait = time.sleep  # A caller can replace it to stop between attempts.

    def complete(self, instruction, data, limit):
        for wait in (10, 60, None):
            reply = self.run(instruction, json.dumps(data, ensure_ascii=False))
            if reply.get("is_error") is False and isinstance(reply.get("result"), str):
                break
            code = reply.get("api_error_status")
            if wait is None or code in (401, 403):
                raise ClaudeError(f"Claude Code failed{f' with API error {code}' if isinstance(code, int) else ''}")
            if self.wait(wait):
                raise ClaudeError("Stopped.")
        self.usage["calls"] += 1
        for field, count in reply["usage"].items():
            if field == "output_tokens":
                self.usage[field] += count
            elif field in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
                self.usage["input_tokens"] += count
        # Chat models like to wrap JSON in a code block. That is packaging, not a wrong answer.
        text = re.sub(r"^```\w*\s*(.*?)\s*```$", r"\1", reply["result"].strip(), flags=re.S)
        if not re.fullmatch(r"\[[\d\s,]*\]|YES|NO", text, re.I):
            self.malformed.append(text[:500])
        return text

    def run(self, instruction, prompt):
        with tempfile.TemporaryDirectory() as home:
            try:
                done = subprocess.run(
                    [self.program, "-p", "--safe-mode", "--model", self.name, "--effort", self.effort, "--max-turns", "1",
                     "--no-session-persistence", "--tools", "", "--strict-mcp-config",
                     "--mcp-config", '{"mcpServers":{}}', "--output-format", "json", "--system-prompt", instruction],
                    input=prompt, capture_output=True, text=True, timeout=self.timeout, cwd=home,
                    env={"PATH": os.environ["PATH"], "HOME": home, "CLAUDE_CODE_OAUTH_TOKEN": self.token,
                         "CLAUDE_CODE_MAX_RETRIES": "2", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
                )
                reply = json.loads(done.stdout)
            except (subprocess.TimeoutExpired, ValueError):
                return {}
        return reply if isinstance(reply, dict) else {}


class SavedSearch:
    """Answers from passages found earlier: {question: {"dense_top_five": [ID], "reranked_top_five": [ID]}}."""

    def __init__(self, passages, found, model):
        self.copies = copy_groups(passages)
        self.texts = {passage["id"]: passage["text"] for passage in passages}
        self.found = found
        self.model = model

    def answer(self, question, *, include_rankings, diagnose_rejections):
        found = self.found[question]
        hits = [Hit(source, self.texts[source], 0.0) for source in found["reranked_top_five"]]
        return {**answer_from_evidence(question, hits, self.model, diagnose_rejections=diagnose_rejections,
                                       copies=self.copies, dense_first=next(iter(found["dense_top_five"]), None)), **found}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", help="Path of the Claude Code command")
    parser.add_argument("model")
    parser.add_argument("report", type=Path, help="Output of evaluation.retrieval --retriever compare --rerank")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    saved = json.loads(args.report.read_text(encoding="utf-8"))
    corpus, labels = load_dataset(split=saved["dense"]["split"])
    found = {before["question"]: {"dense_top_five": before["top_five"], "reranked_top_five": after["top_five"]}
             for before, after in zip(saved["dense"]["queries"], saved["dense_reranked"]["queries"], strict=True)}
    claude = ClaudeCode(args.program, args.model)
    report = evaluate_answers(labels, SavedSearch(corpus["passages"], found, claude), original_ids(corpus))
    report.update(model={"name": claude.name}, usage=claude.usage, malformed_outputs=claude.malformed)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
