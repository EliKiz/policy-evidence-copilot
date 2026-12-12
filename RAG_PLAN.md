# Agreed RAG completion criteria

The target is a working document question-answering system, not a lexical
search scaffold. Focus on this project before the other portfolio proposals.

## Pipeline

Own documents -> stable chunks with source locations -> pretrained embeddings
-> vector search (top 20 candidates) -> separate cross-encoder re-ranking
-> top 5 evidence chunks -> LLM answer with verifiable citations.

Provide a local-document ingestion command, reproducible demo, model/version
metadata, and instructions for running from a clean checkout. Commit only
synthetic or licensed public fixtures. User documents and secrets stay ignored.
Paid API calls require an agreed budget; never fabricate a successful model run.

## Required demonstrations

1. **Embeddings:** encode chunks and questions using the same pretrained model,
   store vectors and model metadata, search by vector similarity. Show a
   paraphrased query that does not depend on literal word overlap. Re-index when
   model, chunking, or source contents change.
2. **Top-five evaluation:** version query-to-relevant-chunk labels. Use a corpus
   substantially larger than five chunks with distractors, paraphrases, and
   unanswerable queries. Hit@5 measures whether any relevant chunk appears in
   the first five; Recall@5 measures the fraction of relevant chunks found.
   Average Hit@5, Recall@5, and the reciprocal rank of the first relevant chunk
   (MRR@5) over answerable queries. Score unanswerable queries separately.
   Keep development and held-out evaluation distinct, and publish per-query
   failures as well as aggregate scores. Do not call development cases held-out.
3. **Re-ranking:** score query/chunk pairs using a separate relevance model over
   the same candidate pool. Report lexical baseline, dense retrieval, and dense
   plus re-ranking on identical corpus/query versions, with Hit@5, Recall@5,
   MRR@5, and latency. Re-ranking cannot recover a chunk absent from candidates;
   record mean candidate recall at 20 too. Report measured regressions honestly rather
   than assuming improvement. Model scores are not calibrated probabilities.
4. **Model answers:** answer using retrieved evidence, cite only supplied chunk
   IDs, check citation membership, and abstain when evidence is insufficient.
   Citation membership alone does not prove that evidence supports a claim;
   evaluate unsupported claims and refusals separately. Treat document text as
   untrusted evidence and test prompt injection fixtures.

## Ordered increments

- [x] Lexical baseline with exact source excerpts and tests.
- [x] Per-query and aggregate ranking metrics, validated on development fixtures.
- [x] Expanded synthetic corpus and versioned development relevance labels.
- [ ] Separate held-out relevance labels and comparison report.
- [x] Pretrained embeddings, content-keyed index, and development comparison.
- [x] Cross-encoder re-ranking with before/after evaluation report.
- [x] LLM answering, citation checks, and unanswerable-query evaluation.
- [ ] Clean-checkout end-to-end demo and documented measured limitations.

Current state: lexical retrieval, dense retrieval, and cross-encoder
re-ranking feed a local answer model. The development evaluation covers cited
answers and explicit abstentions.
