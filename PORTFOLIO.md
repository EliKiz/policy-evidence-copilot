# Portfolio roadmap

Independent demonstrations using synthetic or licensed public data only. No
employer code, documents or customer data. AI-assisted development is
disclosed in the [README](README.md) and commit history.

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

Each change starts from one acceptance criterion on its own branch, with tests
and a reviewed diff. It is merged after CI and review pass on the latest commit.
