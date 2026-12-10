# Portfolio roadmap

Original ideas aligned with the supplied AI Engineer resume. The Instagram reel was inaccessible, so these are not attributed to it. All projects are independent demonstrations using synthetic or licensed public data, never employer assets.

| Project | Demonstrates | Completion evidence |
|---|---|---|
| Policy Evidence Copilot | RAG, citations, evaluation, API/UI | Reproducible demo and held-out evaluation with failure analysis |
| Application Review Agent | Typed tool calls, state, escalation | Synthetic applications, missing-field checks, unauthorized-action tests and replayable traces |
| RAG Evaluation Lab | Retrieval comparisons and observability | Reproducible lexical/embedding comparison, latency/cost results and redacted traces |

## Current priority

Complete the first RAG project against [RAG_PLAN.md](RAG_PLAN.md): embeddings,
top-five retrieval evaluation, separate re-ranking, and model answers with
citations. Top-five metrics have tests and run against the small lexical
development fixture. Dense retrieval results are still pending. Other
projects and application tools are deferred until the RAG criteria are met.

## Current delivery

Offline lexical retrieval with exact excerpts, top-five ranking metrics, unit
tests, five development evaluation cases, and CI. Embeddings, re-ranking and
model-generated answers are planned.

## Workflow

Select one acceptance criterion from README, create a branch, implement, test, inspect the diff, and commit a meaningful change at its real time. Disclose AI assistance. Once GitHub is connected, push a branch and review the diff and hosted CI before merging. Never backdate or make empty activity commits. Never put the personal resume into the public repository.

## GitHub assessment

Connected account: EliKiz. Public repository: https://github.com/EliKiz/policy-evidence-copilot. Connector access is confirmed. Shell Git authentication failed, so the initial publication uses the GitHub connector. Local bootstrap commits are preserved locally; remote publication has its own commit history. Hosted CI status must be checked separately.

## Daily automation

The schedule is managed in the originating Codex chat. A useful increment
starts on a branch. Merge after addressing actionable Claude findings and
verifying that review and CI passed for the latest commit. Disclose AI
assistance and skip commits when there is no useful change.
