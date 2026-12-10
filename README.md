# Policy Evidence Copilot

Independent portfolio project using **synthetic data only**. No employer code, documents, customers, or proprietary policies. AI-assisted development is disclosed in the commit history.

## Current milestone: offline retrieval baseline

A dependency-free Python CLI retrieves exact policy excerpts with stable source IDs. It returns no evidence when no token matches. It does **not** generate answers, call an LLM, implement a complete RAG system, or determine eligibility. A shared word can still retrieve irrelevant evidence; this is a baseline to measure and improve, not a banking product.

Requires Python 3.11 or newer. From this directory:

```sh
python3 copilot.py "proof of address"
python3 -m unittest discover -s tests -v
```

Example: the first excerpt for `proof of address` is `synthetic/identity/v1#1`. All data is bundled; no credentials or network needed.

## Design

Question -> lowercase tokenization -> weighted lexical ranking -> exact excerpts + source IDs.
Weights use corpus document frequency; ranking ties use source ID. Data is trusted local fixture content. Document instructions are never executed. A future LLM adapter must treat retrieved documents as untrusted and validate output citations.

## Agreed target: complete RAG

See [RAG_PLAN.md](RAG_PLAN.md) for completion criteria. The required pipeline is
own documents -> pretrained embeddings -> vector search -> cross-encoder
re-ranking -> model answer with citations. Evaluation must compare retrieval
before and after re-ranking using Hit@5, Recall@5, MRR@5 and candidate recall.

`retrieval_metrics.py` implements top-five metrics with boundary tests. The
versioned synthetic development corpus provides a first comparison baseline.
Next come embeddings, re-ranking, and model answering in that order. Other
portfolio projects, UI expansion, and tracing are deferred until the RAG
criteria are met.

## Development

Use short branches, implement one acceptance criterion, run tests, inspect the diff, and commit meaningful changes. CI runs tests on push and pull requests. Document AI assistance. Address actionable Claude findings and wait for review and CI on the final commit before merging. Public code, documentation, commits, and reviews use English.

## Evaluation

Run `python3 evaluate.py`. The five development cases report Hit@5, Recall@5, MRR@5, and candidate recall at 20, plus the original top-three regression and false evidence checks. The corpus has three chunks, so top-five scores are only a smoke check. A larger benchmark with separate held-out questions is planned.

Run `python3 benchmark_retrieval.py` for the expanded development fixture.
The [Riverglass dataset](data/retrieval_v1/) contains 30 fictional policy
passages and 21 labeled queries, including overlapping policies, questions
that require multiple passages, and five unanswerable questions. The JSON
report includes retrieved chunk IDs and individual misses. It counts
unanswerable queries with any candidates separately from ranking metrics.
Returning a candidate does not mean a future answer model should use it.

The lexical baseline has Hit@5 of 93.75%, Recall@5 of 90.63%, and candidate
recall at 20 of 100% on the 16 answerable development queries. For example,
`q12` asks for a statement for an account that was “shut down.” The relevant
closed-account policy is in the candidate pool but outside the first five.
The labels were written alongside the corpus. A held-out benchmark and
measurements for dense retrieval and re-ranking remain separate milestones.

## Daily work policy

A daily Codex task selects one backlog item and prepares a pull request. It
   checks that Claude approved the exact PR head commit, addresses actionable
findings, and merges only after CI and the required `Claude approval` check
succeed on that commit. If enforcement or review is unavailable, the pull
request stays open.

## Independent Claude review

[Claude PR review](.github/workflows/claude-review.yml) runs when the repository
owner opens, reopens, or updates one of their own pull requests from a branch
in this repository. Claude Sonnet receives the diff as text with tools
disabled. The GitHub Actions bot updates one summary comment in Conversation
and opens inline threads in Files changed for findings on validated diff
lines. The summary names the reviewed commit and includes findings without a
valid inline location. A rerun reuses a review only if the commit and its
structured verdict and findings match. If Claude returns an explicit approval
with no findings, the bot submits a GitHub approval for that commit. The
`Claude approval` check verifies the current commit and the resulting
`APPROVED` review from the bot. A human approval, a stale approval, a skipped
or failed review, or a verdict with findings does not satisfy this check. The
Python CI runs separately.

1. In a local Claude Code terminal, run `claude setup-token` and authorize it
   with your Claude subscription.
2. Add the token value to [this repository's Actions secrets](https://github.com/EliKiz/policy-evidence-copilot/settings/secrets/actions)
   as `CLAUDE_CODE_OAUTH_TOKEN`.
3. Open or update a PR or rerun the review workflow from the Actions tab.

The workflow skips model calls until the secret exists and skips diffs over
96,000 bytes. It checks that GitHub returned the full file list and all text
changes before sending the diff. OAuth calls use the subscription's usage limits. The workflow
uses the official Claude Code CLI and the standard GitHub Actions bot, so
it does not require installing a separate GitHub app.

To enforce the gate on `master`, enable **Allow GitHub Actions to create and
approve pull requests** in Actions settings for this repository. In the branch
rule, require pull requests and the status check **Claude approval** from
GitHub Actions, including for administrators. The check verifies the approval
it publishes, so a generic required approval count alone is insufficient.
