# Portfolio roadmap

Original ideas aligned with the supplied AI Engineer resume. The Instagram reel was inaccessible, so these are not attributed to it. All projects are independent demonstrations using synthetic or licensed public data, never employer assets.

| Project | Demonstrates | Completion evidence |
|---|---|---|
| Policy Evidence Copilot | RAG, citations, evaluation, API/UI | Reproducible demo and held-out evaluation with failure analysis |
| Application Review Agent | Typed tool calls, state, escalation | Synthetic applications, missing-field checks, unauthorized-action tests and replayable traces |
| RAG Evaluation Lab | Retrieval comparisons and observability | Reproducible lexical/embedding comparison, latency/cost results and redacted traces |

## Current priority

Run the [end-to-end demo](README.md#run-the-end-to-end-demo) to reproduce
the document-to-answer flow described in [RAG_PLAN.md](RAG_PLAN.md).
Start the [local REST API](README.md#run-the-local-rest-api) with
[Docker Compose](README.md#start-with-docker-compose) to query a configured
corpus from another application.

## Current delivery

The local pipeline ingests text, Markdown, and PDF files. It retrieves
passages using embeddings, reranks the shortlist, and produces extractive
answers with citations or an explicit abstention. The [evaluation report](README.md#held-out-retrieval-questions)
covers lexical, dense, and reranked retrieval on separate development and
held-out questions. Citation coverage and refusals are reported separately for both splits.

## Workflow

Select one acceptance criterion from README, create a branch, implement, test, inspect the diff, and commit a meaningful change at its real time. Disclose AI assistance. Once GitHub is connected, push a branch and review the diff and hosted CI before merging. Never backdate or make empty activity commits. Never put the personal resume into the public repository.

## GitHub assessment

Connected account: EliKiz. Public repository: https://github.com/EliKiz/policy-evidence-copilot. Connector access is confirmed. Shell Git authentication failed, so the initial publication uses the GitHub connector. Local bootstrap commits are preserved locally; remote publication has its own commit history. Hosted CI status must be checked separately.

## Daily automation

The schedule is managed in the originating Codex chat. A useful increment
starts on a branch. Merge after addressing actionable Claude findings and
verifying that review and CI passed for the latest commit. Disclose AI
assistance and skip commits when there is no useful change.
