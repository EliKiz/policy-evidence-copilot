#!/usr/bin/env bash
# Run the closed exam with Claude on a Claude subscription. See docs/exam.md.
# Usage: POLICY_EXAM_FILE=~/exam/exam.json bash evaluation/exam_claude.sh [--runs 3] [--failed]
set -euo pipefail
cd "$(dirname "$0")/.."
: "${POLICY_EXAM_FILE:?Name the exam file in POLICY_EXAM_FILE}"

if [[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]]; then
  # Until an empty line: a token copied from a narrow terminal has line breaks.
  # Left unread, the rest would go to the shell and its history.
  printf "Paste the token from 'claude setup-token' (hidden) and press Enter twice: "
  CLAUDE_CODE_OAUTH_TOKEN=
  while IFS= read -rs line && [[ -n "$line" ]]; do
    CLAUDE_CODE_OAUTH_TOKEN+=$line
  done
  echo
fi
token=$CLAUDE_CODE_OAUTH_TOKEN
unset CLAUDE_CODE_OAUTH_TOKEN

docker compose --profile exam build exam exam-claude
# The search has the pip packages but no token, the other container has the token but no packages.
# Only passage IDs pass between them.
docker compose run --rm -T --no-deps exam --search |
  CLAUDE_CODE_OAUTH_TOKEN=$token docker compose run --rm -T --no-deps exam-claude \
    --claude /opt/claude-code/bin/claude "$@"
