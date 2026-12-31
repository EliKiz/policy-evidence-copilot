#!/usr/bin/env bash
# Run the single-user workspace with the local ChatGPT sign-in.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x .venv/bin/python ]]; then
  export PATH="$PWD/.venv/bin:$PATH"
fi
bundled=/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS
if ! command -v codex >/dev/null && [[ -x "$bundled/codex" ]]; then
  export PATH="$bundled:$PATH"
fi
command -v codex >/dev/null || { echo "Install the Codex CLI and sign in with ChatGPT." >&2; exit 1; }
unset OPENAI_API_KEY CODEX_API_KEY CLAUDE_CODE_OAUTH_TOKEN
export POLICY_ANSWER_PROVIDER=luna
echo "GPT-6 Luna uses your ChatGPT sign-in. OpenAI receives questions and matching passages."
echo "Use synthetic data only. Open http://127.0.0.1:8000 when startup completes."
exec python3 -m uvicorn policy_copilot.api:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
