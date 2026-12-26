# Evaluation

The evaluation uses 299 passages from 58 documents of Riverglass, a fictional
bank, with 93 development and 20 held-out questions. The documents are messy on
purpose:

- 24 verbatim copies of rules in a branch handbook and a call center FAQ
- 26 outdated rules with different numbers, marked as archived or superseded
- similar rules for similar products, such as savings and deposits
- meeting notes, template letters and empty pages

Twenty development and four held-out questions have no answer in the documents.
Labels name the original passage, and a verbatim copy counts as the original.
The data is in `data/retrieval_v2`. The demo keeps the 30 passages in
`data/retrieval_v1`, which are also part of the evaluation set. Everything below
runs in CI on CPU.

## Answers

Results of the [December 25 run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51745522010)
with Qwen3.5-4B in 4-bit quantization (Q4_K_M).

| Split | Complete answers with exact sources | Unanswerable questions refused |
|---|---:|---:|
| Development | 55 of 73 | 19 of 20 |
| Held-out | 15 of 16 | 4 of 4 |

The model was chosen on the development questions. The held-out questions were run
only for the chosen one. Evaluation time includes model loading and search on a
GitHub runner with four threads.

| Answer model | Complete | False answers | Malformed | Time |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B, full precision (previous) | 53 of 73 | 10 of 20 | 0 | 795 s |
| Qwen2.5-1.5B, 8-bit | 22 of 73 | 10 of 20 | 0 | 1,090 s |
| Qwen3-1.7B, 8-bit | 13 of 73 | 0 of 20 | 36 | 616 s |
| Qwen3.5-2B, 8-bit | 40 of 73 | 3 of 20 | 0 | 331 s |
| **Qwen3.5-4B, 4-bit** | **55 of 73** | **1 of 20** | **0** | **567 s** |

The first row ran in Transformers and the others in llama.cpp, all with the same
prompts. The prompts were written for Qwen2.5-1.5B, so this does not rank the models
in general.

What remains:

- **Outdated and extra sources.** Thirteen answers miss a source or add a wrong one.
  Five of them cite an archived rule next to the current one.
- **Refusals.** Four answerable questions were refused. Two of them lacked a passage
  in the top five.

Two questions (`q80`, `q85`) were relabeled as answerable after the first run on
this corpus, because the documents say that the matter is still open.

```sh
python -m evaluation.answers --split held-out --output report.json
python -m evaluation.coverage report.json
```

The second command checks that each answer shows every required sentence.

## Retrieval

| Held-out questions | Hit@5 | Recall@5 | MRR@5 | Mean latency |
|---|---:|---:|---:|---:|
| Lexical | 87.5% | 84.4% | 0.781 | 0.44 ms |
| MiniLM vectors | 100% | 100% | 0.938 | 12.38 ms |
| MiniLM vectors + cross-encoder | 100% | 100% | 0.922 | 96.19 ms |

| Development questions | Hit@5 | Recall@5 | MRR@5 | Mean latency |
|---|---:|---:|---:|---:|
| Lexical | 82.2% | 80.1% | 0.633 | 0.47 ms |
| MiniLM vectors | 93.2% | 91.8% | 0.856 | 12.07 ms |
| MiniLM vectors + cross-encoder | 95.9% | 95.2% | 0.929 | 85.61 ms |

From the [same day](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51733759849),
with the corrected labels. Hit@5 is the share of questions with a relevant passage
in the first five. Recall@5 is the share of all relevant passages found there.
MRR@5 rewards placing the first one higher. A copy takes up one of the five places.

To see which questions changed, run the comparison with `--rerank` and read
`dense_reranked.evidence_changes_at_5`. Each entry lists the relevant passage
IDs that entered or left the top five for one question. Copies count as their
originals. A swap appears even when recall stays flat. Reordering the same
evidence can change MRR without producing an entry.

On the development set, reranking brought a relevant passage into the top
five for q04, q05 and q72 without dropping any labeled evidence. On the
held-out set, the evidence stayed the same and MRR fell from 0.938 to 0.922.

```sh
python -m evaluation.retrieval --retriever compare --rerank --split held-out
```

## Merge gates

Two checks protect quality on every pull request. Both use the development
questions only, so nobody tunes the system to the held-out ones. The limits record
the current results. They are not targets.

| Check | Fails when |
|---|---|
| `Retrieval quality` | More than 4 of 73 questions miss a labeled passage in the reranked top five |
| `Answer quality` | Fewer than 55 of 73 answers are complete with exact sources, more than 5 displayed answers omit a required sentence, more than 1 of 20 unanswerable questions gets an answer, or any output is malformed |

A pull request that changes nothing either check measures passes at once. When a
result improves, tighten its limit in `evaluation/coverage.py` or
`evaluation/retrieval.py`. Do not loosen a limit to make a pull request pass.

## Limits

- The documents and questions were written with an AI model, and the maintainer
  has not yet reviewed every label. Real documents are longer and less regular.
- The new documents were written with the existing held-out questions known, and
  those questions have been inspected during development. New hidden questions
  are needed for an unbiased estimate.
- With 16 answerable and four unanswerable held-out questions, small differences are noise.
- An exact quote proves where the text came from, not that it fully answers the
  question.

Earlier experiments with Qdrant at 100,000 passages and larger Qwen models are
kept in the [Git history](https://github.com/EliKiz/policy-evidence-copilot/tree/a4f224c).
