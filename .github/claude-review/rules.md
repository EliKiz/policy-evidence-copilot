# Review rules for Policy Evidence Copilot

The maintainer owns these rules. Pull requests can propose changes to them,
but a change only applies to reviews after it is merged into the default
branch. Violations are blocking unless marked important.

1. Data: commit only synthetic or licensed public fixtures. Real customer,
   employer, personal or proprietary content is blocking.
2. Secrets: no credentials, tokens or personal data in code, fixtures, logs,
   documentation or test output.
3. Tests: changed behavior needs tests that would fail without the change.
   Tests run offline, without network access or credentials.
4. CI and review: changes under `.github/` that skip, weaken or bypass the
   tests or this review are blocking. Examples: narrowing triggers, lowering
   severities, ignoring findings, checking out or executing pull request code
   in a job that holds secrets, or exposing secrets to pull request code.
5. Model answers (planned LLM adapter): retrieved documents are untrusted.
   Answers must cite retrieved source IDs, and the code must validate those
   citations.
6. Important: the core CLI uses only the Python 3.11+ standard library. A new
   runtime dependency needs a stated reason.
7. Important: documentation must not present development fixtures as a
   held-out benchmark. Reported metrics must match what `evaluate.py` or
   `benchmark_retrieval.py` computes.
8. Important: public code, documentation and commit messages are in English.
