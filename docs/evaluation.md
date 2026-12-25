# Evaluation

The Riverglass fixture has 30 synthetic policy passages, 21 development questions
and 20 held-out questions. Nine of the 41 questions have no answer in the
documents. Everything below runs in CI on CPU.

## Answers

Results of the [December 24 run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51516723969).

| Split | Answered | Exact sources cited | Unanswerable questions refused |
|---|---:|---:|---:|
| Development | 13 of 16 | 13 of 16 | 5 of 5 |
| Held-out | 12 of 16 | 12 of 16 | 4 of 4 |

All seven missed answers had the right passage in the top five. They were lost
later, when the small model selected sentences or checked its own selection.
That makes answer selection, not search, the first thing to improve.

```sh
python -m evaluation.answers --split held-out --output report.json
python -m evaluation.coverage report.json
```

The second command checks that each answer shows every required sentence. CI
fails if a displayed development answer omits one, if an unanswerable development
question gets an answer, or if fewer than 13 development answers are complete.
Held-out results are reported without a threshold.

## Retrieval

| Held-out questions | Hit@5 | Recall@5 | MRR@5 | Mean latency |
|---|---:|---:|---:|---:|
| Lexical | 100% | 100% | 0.872 | 0.07 ms |
| MiniLM vectors | 100% | 100% | 0.969 | 7.45 ms |
| MiniLM vectors + cross-encoder | 100% | 100% | 0.938 | 105.26 ms |

| Development questions | Hit@5 | Recall@5 | MRR@5 | Mean latency |
|---|---:|---:|---:|---:|
| Lexical | 93.75% | 90.63% | 0.745 | 0.05 ms |
| MiniLM vectors | 100% | 100% | 0.906 | 6.82 ms |
| MiniLM vectors + cross-encoder | 100% | 100% | 0.969 | 92.29 ms |

From the [held-out](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/49213051874)
and [development](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/48790126377)
runs. Hit@5 is the share of questions with a relevant passage in the first five.
Recall@5 is the share of all relevant passages found there. MRR@5 rewards placing
the first one higher.

```sh
python -m evaluation.retrieval --retriever compare --rerank --split held-out
```

## Merge gates

Two checks protect quality on every pull request. Both use the development
questions only, so nobody tunes the system to the held-out ones.

| Check | Fails when |
|---|---|
| `Retrieval quality` | A labeled passage is missing from the reranked top five for any answerable question |
| `Answer quality` | Fewer than 13 of 16 answers are complete, a displayed answer omits a required sentence, or an unanswerable question gets an answer |

A pull request that changes nothing either check measures passes at once. When
the number of complete answers rises, raise the threshold in
`evaluation/coverage.py` with it. Do not lower a threshold to make a pull request pass.

## Limits

- The corpus is tiny. Vector search returns 20 of 30 passages, so high retrieval
  scores say little about larger collections.
- With 32 answerable and nine unanswerable questions, small differences are noise.
  Zero false answers in nine is still compatible with a real rate near 30%.
- The held-out questions have been inspected during development. New questions
  are needed for an unbiased estimate.
- An exact quote proves where the text came from, not that it fully answers the
  question.

Earlier experiments with Qdrant at 100,000 passages and larger Qwen models are
kept in the [Git history](https://github.com/EliKiz/policy-evidence-copilot/tree/a4f224c).
