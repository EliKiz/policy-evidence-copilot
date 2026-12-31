#!/usr/bin/env bash
# Usage: POLICY_EXAM_FILE=~/exam/exam.json bash evaluation/exam_openai.sh --runs 3
set -euo pipefail

if [[ ${1:-} == --help ]]; then
  echo 'Usage: POLICY_EXAM_FILE=~/exam/exam.json bash evaluation/exam_openai.sh [--runs 3] [--failed]'
  exit 0
fi

if [[ -z "${POLICY_EXAM_FILE:-}" && -t 0 ]]; then
  read -r -s -p "Path to the same exam JSON file (input hidden): " POLICY_EXAM_FILE
  printf '\n' >&2
fi
: "${POLICY_EXAM_FILE:?Set POLICY_EXAM_FILE to the exam JSON file}"
case "$POLICY_EXAM_FILE" in
  '~/'*) POLICY_EXAM_FILE="$HOME/${POLICY_EXAM_FILE:2}" ;;
  /*) ;;
  *) POLICY_EXAM_FILE="$PWD/$POLICY_EXAM_FILE" ;;
esac
if [[ ! -f "$POLICY_EXAM_FILE" || ! -r "$POLICY_EXAM_FILE" ]]; then
  echo "The exam file is missing or unreadable. Check POLICY_EXAM_FILE." >&2
  exit 1
fi
export POLICY_EXAM_FILE
cd "$(dirname "$0")/.."

# The desktop app bundles a CLI on macOS, even when it is absent from the terminal PATH.
bundled=/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS
if ! command -v codex >/dev/null && [[ -x "$bundled/codex" ]]; then
  export PATH="$bundled:$PATH"
fi
command -v codex >/dev/null || { echo "Install the Codex CLI and sign in with ChatGPT." >&2; exit 1; }
command -v python3 >/dev/null || { echo "Install Python 3.11 or later." >&2; exit 1; }

# Only the search container needs ML packages. Codex keeps its ChatGPT sign-in on the host.
unset OPENAI_API_KEY CODEX_API_KEY CLAUDE_CODE_OAUTH_TOKEN LANGFUSE_PUBLIC_KEY
docker compose --profile exam build exam >&2
docker compose run --rm -T --no-deps exam --search |
  python3 -B -u -m evaluation.exam "$POLICY_EXAM_FILE" --luna "$@"
