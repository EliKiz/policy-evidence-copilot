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

`retrieval_metrics.py` implements top-five metrics with boundary tests. These
are metric correctness checks, not measured dense retrieval results. The
current three-document corpus is too small for a meaningful top-five benchmark.
Next: expand the corpus and relevance labels, then implement embeddings,
re-ranking, and model answering in that order. Other portfolio projects, UI
expansion, and tracing are deferred until the RAG criteria are met.

## Development

Use short branches, implement one acceptance criterion, run tests, inspect the diff, and commit meaningful changes. CI runs tests on push and pull requests. Never backdate commits, create empty activity commits, or schedule pushes just to fill the contribution graph. Automated work must describe the real change and disclose AI assistance. Human review is required before adding portfolio claims or publishing generated changes.

## Evaluation

Run `python3 evaluate.py`. Five development cases check recall@3, MRR@3, and false evidence rate for two no-answer queries. These fixtures were written alongside the implementation and are deliberately small. Scores demonstrate regression checks only. CI fails when this fixture regresses. A separate, larger held-out set remains planned.

## Daily work policy

A useful daily session selects one backlog item, implements it, checks behavior, and records results. A day with no meaningful change needs no commit. A daily development task is enabled for 13:00 Asia/Almaty in the originating Codex chat. Future automation should prepare a local branch or draft PR, disclose assistance, stop on failed checks, and report blockers. It must never invent work history, manufacture activity, use private employer data, or merge/publish without the agreed review policy.

## Independent Claude review

[Claude PR review](.github/workflows/claude-review.yml) runs when the repository
owner opens, reopens, or updates one of their own pull requests from a branch
in this repository. Claude Sonnet receives the diff as text with tools
disabled. A GitHub Actions bot posts or updates a single comment naming the
reviewed commit. The Python CI runs separately.

1. In a local Claude Code terminal, run `claude setup-token` and authorize it
   with your Claude subscription.
2. Add the token value to [this repository's Actions secrets](https://github.com/EliKiz/policy-evidence-copilot/settings/secrets/actions)
   as `CLAUDE_CODE_OAUTH_TOKEN`.
3. Open or update a PR or rerun the review workflow from the Actions tab.

The workflow skips model calls until the secret exists and skips diffs over
96,000 bytes. OAuth calls use the subscription's usage limits. The workflow
uses the official Claude Code CLI and the standard GitHub Actions bot, so
it does not require installing a separate GitHub app.
