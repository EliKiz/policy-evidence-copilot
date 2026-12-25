# Development

## Layout

| Path | Contents |
|---|---|
| `policy_copilot/` | Application: ingestion, search, answers, API and web interface |
| `evaluation/` | Retrieval and answer measurements run in CI |
| `data/` | Synthetic policies and labeled questions |
| `tests/` | Offline tests and Compose smoke tests |

## Tests

```sh
python -m pip install -r requirements/pdf.txt -r requirements/api-test.txt
python -m unittest discover -s tests
```

These run without models or network access. Set `RUN_MODEL_API_TESTS=1` with the
model dependencies installed to include the real CPU models.

Use short branches with one change each. Public code, documentation and commits
are in English. AI assistance is disclosed in the commit history.

## Daily work policy

A daily Codex task selects one backlog item and prepares a pull request. It
merges only when GitHub shows the required checks green on the PR head
commit: the Python tests, `Claude approval` and `Claude review`. When Claude reports a
finding, Codex fixes the code and pushes. If it disagrees, it replies in the
thread with its reasoning and leaves the decision to the maintainer. Codex
never resolves or unresolves Claude threads, edits bot comments, re-runs or
dispatches the review, or changes `.github/claude-review/` or the review
workflow in a feature pull request. If a check is pending, failed or
unavailable, the pull request stays open.

## Independent Claude review

[Claude PR review](../.github/workflows/claude-review.yml) reviews every pull
request, including pull requests from forks. It acts as an independent critic
for the maintainer, for Codex and for outside contributors.

**Independence.** The workflow runs on `pull_request_target`, so GitHub always
takes the workflow, the prompt ([instructions](../.github/claude-review/instructions.md))
and the [review rules](../.github/claude-review/rules.md) from the default
branch. A pull request cannot change the reviewer that reviews it. Changes to
the reviewer apply only after they are merged. Pull request content is fetched
through the API as data. No job checks out, installs or executes pull request
code. The job that holds the Claude token has no GitHub permissions, and the
jobs that write to GitHub have no Claude token. The job that publishes the
result has `contents: write`, because GitHub refuses to resolve review threads
without it; the `master` ruleset still blocks direct pushes.

**What Claude sees.** The numbered diff, the full text of changed files (up to
240 KB in total, smallest files first), the pull request description, the
project rules and its own earlier findings with their replies. A file that no
longer fits is shown around each change with 80 lines of margin (25 if that
does not fit either). When GitHub omits or truncates a large file's patch, the
reviewer computes the diff from the file at the merge base and at the head
commit, as long as the numbered diff stays under 96,000 bytes. The description
and replies are marked as untrusted claims. Claude Code runs with all tools
disabled.

**Memory across commits.** On each new commit Claude reviews the whole pull
request again and decides, for every open finding from earlier commits,
whether it is fixed, withdrawn or still open. The bot resolves fixed and
withdrawn threads with a short reply, posts that reply once per commit even
when a run is repeated, and does not repeat open ones. It opens threads only
for new findings.

**Approval.** A clean review submits an APPROVE review as `github-actions[bot]`
for the exact head commit. The publisher verifies the returned review ID,
author, commit, verdict marker and latest decision before setting both
`Claude review` and `Claude approval` to success. Open findings of either
severity, failed reviews and changed files that could not be reviewed as text
(binary files, files over 1 MB, or a diff that would not fit) prevent
approval. PNG, JPEG, GIF and WebP files directly in `docs/images/` are the
exception: they do not block, and the summary lists them so that a person looks
at them before merging. A finding about the pull request as a whole, or about a file it does
not change or deletes, is posted as a thread on the first changed file that
still exists, so it blocks like any other finding and a maintainer can dismiss
it the same way. A refresh can verify an existing approval only. Run a fresh review
after addressing findings. A new commit needs its own approval.

**Who can dismiss a finding.** A maintainer resolves the thread, then runs
the workflow manually from the Actions tab with the pull request number. That
fresh review sees the dismissed thread and does not repeat it. A plain re-run
of a commit that was already reviewed only refreshes the verdict from the
threads, without calling the model, and cannot approve a commit whose review
had findings. If anyone else, such as the pull request author, resolves a
thread of either severity, the bot reopens it.

**Outside contributors.** Their pull requests are reviewed automatically.
To protect the subscription allowance, automatic reviews of a pull request
from someone without write access are limited to 5 per day (repository
variable `CLAUDE_REVIEW_OUTSIDER_DAILY_LIMIT`). After that the status is
`error` until a maintainer re-runs the workflow. Outside contributors cannot
push to this repository or merge: only people with write access can.

### Setup

1. In a local Claude Code terminal, run `claude setup-token` and authorize it
   with your Claude subscription.
2. Add the token to [this repository's Actions secrets](https://github.com/EliKiz/policy-evidence-copilot/settings/secrets/actions)
   as `CLAUDE_CODE_OAUTH_TOKEN`.
3. Optional [repository variables](https://github.com/EliKiz/policy-evidence-copilot/settings/variables/actions):
   `CLAUDE_REVIEW_MODEL` (default `claude-opus-5-6`, run at medium effort) and
   `CLAUDE_REVIEW_OUTSIDER_DAILY_LIMIT` (default `5`).
4. Allow the trigger. Since December 2, 2026, GitHub blocks
   `pull_request_target` in public repositories by default, and a blocked
   workflow fails at startup without setting the status. In
   [Actions policies](https://github.com/EliKiz/policy-evidence-copilot/settings/actions/rules/28726)
   (Settings → Actions → Policies), keep the active policy that targets only
   `.github/workflows/claude-review.yml` and allows the `pull_request_target`
   and `workflow_dispatch` events. Other workflows stay under the default
   block. This is safe only because the reviewer never checks out or runs pull
   request code.
5. In [Rules](https://github.com/EliKiz/policy-evidence-copilot/settings/rules),
   add a branch ruleset for `master`: require a pull request before merging,
   block force pushes, and require the status checks `Claude approval` (GitHub Actions), `Claude review`,
   `test (3.11)`, `test (3.12)`, `test (3.13)`, `Retrieval quality` and
   `Answer quality`. Leave the bypass list empty
   so the gate also applies to the maintainer account that Codex uses.

6. In Settings → Actions → General, enable **Allow GitHub Actions to create
   and approve pull requests**. Keep default workflow permissions read-only.

Run the reviewer's tests with the rest of the suite:
`python3 -m unittest discover -s tests -v`.
