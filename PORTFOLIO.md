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
citations. Other projects are deferred. Daily work at 13:00 Asia/Almaty follows
these criteria. Top-five metric arithmetic has tests; dense retrieval results
are not available yet.

## Current delivery

Offline lexical retrieval with exact excerpts, eight tests, five development evaluation cases and CI configuration. LLM generation, embeddings, API, UI and Langfuse are planned. Lexical overlap alone does not establish answer relevance. Small development fixtures do not demonstrate general quality.

## Workflow

Select one acceptance criterion from README, create a branch, implement, test, inspect the diff, and commit a meaningful change at its real time. Disclose AI assistance. Once GitHub is connected, push a branch and review the diff and hosted CI before merging. Never backdate or make empty activity commits. Never put the personal resume into the public repository.

## GitHub assessment

Connected account: EliKiz. Public repository: https://github.com/EliKiz/policy-evidence-copilot. Connector access is confirmed. Shell Git authentication failed, so the initial publication uses the GitHub connector. Local bootstrap commits are preserved locally; remote publication has its own commit history. Hosted CI status must be checked separately.

## Daily automation

Enabled daily at 13:00 Asia/Almaty in the originating Codex chat. Select one useful backlog item, work on a branch, run checks and prepare a draft PR when possible. Disclose AI assistance. Never manufacture activity, backdate commits or merge automatically. If no useful change exists, skip the commit. Verify project and GitHub access on each run.
