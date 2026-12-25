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

Results of the [December 25 run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51733759736).
After it, two questions (`q80`, `q85`) were relabeled as answerable, because the
documents say that the matter is still open and the system quoted exactly that.
This raised both development scores: before it, they were 51 of 71 and 10 of 22.

| Split | Complete answers with exact sources | Unanswerable questions refused |
|---|---:|---:|
| Development | 53 of 73 | 10 of 20 |
| Held-out | 11 of 16 | 3 of 4 |

On the earlier 30 passages the same system completed 13 of 16 development
answers and refused all five unanswerable questions. The larger set shows two
weaknesses that the small one hid:

- **False answers.** Half of the unanswerable development questions get a related
  quote instead of a refusal. Asked for the interest rate on a term deposit, the
  system quotes the early withdrawal penalty.
- **Outdated and extra sources.** The model sometimes cites an archived rule or a
  rule for another product, alone or next to the right one.

Of the nine answerable development questions that were refused, one lacked its
passages in the top five. The other eight were lost when the model selected
sentences or checked its own selection.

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
| `Answer quality` | Fewer than 53 of 73 answers are complete with exact sources, more than 6 displayed answers omit a required sentence, more than 10 of 20 unanswerable questions get an answer, or any output is malformed |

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
