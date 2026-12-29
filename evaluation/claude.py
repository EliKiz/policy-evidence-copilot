"""Claude as the answer model, for the comparison run in CI only. The product never calls it."""

import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


URL = "https://api.anthropic.com/v1/messages"


class ClaudeModel:
    def __init__(self, name):
        self.name = name
        self.key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not self.key:
            raise ValueError("Set ANTHROPIC_API_KEY to evaluate a Claude model")
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def complete(self, instruction, data, limit):
        # Without this field Claude thinks first and spends the short output limit on it.
        # Haiku 5.5 can turn thinking off, Sonnet 5.6 and Opus 5.6 answer with error 400.
        body = {"model": self.name, "max_tokens": limit, "thinking": {"type": "disabled"}, "system": instruction,
                "messages": [{"role": "user", "content": json.dumps(data, ensure_ascii=False)}]}
        request = Request(URL, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "x-api-key": self.key, "anthropic-version": "2026-10-21"})
        for wait in (2, 8, 30, 60, None):
            try:
                with urlopen(request, timeout=60) as response:
                    reply = json.load(response)
                break
            except HTTPError as error:
                if wait is None or error.code != 429 and error.code < 500:
                    detail = error.read(500).decode(errors="replace")
                    raise RuntimeError(f"Claude API error {error.code}: {detail}") from None
            except (URLError, TimeoutError, ConnectionError):
                if wait is None:
                    raise
            time.sleep(wait)
        self.usage["calls"] += 1
        for field in ("input_tokens", "output_tokens"):
            self.usage[field] += reply["usage"][field]
        return "".join(block["text"] for block in reply["content"] if block["type"] == "text").strip()
