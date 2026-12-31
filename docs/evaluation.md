# Evaluation

The evaluation uses 299 passages from 58 documents of Riverglass, a fictional
bank, with 133 development and 20 held-out questions. The documents are messy on
purpose:

- 24 verbatim copies of rules in a branch handbook and a call center FAQ
- 26 outdated rules with different numbers, marked as archived or superseded and
  given an end date, so the search skips them
- similar rules for similar products, such as savings and deposits
- meeting notes, template letters and empty pages

Four more passages are [limited to a role](usage.md#documents-for-one-role). The evaluation
asks without a role and leaves them out. The Compose test checks that they reach only
their roles.

Sixty development and four held-out questions have no answer in the documents. Most
ask for a detail that a similar rule leaves out, or that only another product has.
Labels name the original passage, and a verbatim copy counts as the original.
The data is in `data/retrieval_v2`, which the workspace also opens by default. The
command line demo keeps the 30 passages in `data/retrieval_v1`, which are also part of the evaluation set. Everything below
runs in CI on CPU.

## Answers

Development results of [four December 26 runs](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51925370972)
and the [held-out run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51898684242)
of the same day, with Qwen3.5-4B in 4-bit quantization (Q4_K_M).

| Split | Complete answers with exact sources | Unanswerable questions refused |
|---|---:|---:|
| Development | 61 or 62 of 73 | 51 of 60 |
| Held-out | 16 of 16 | 4 of 4 |

Identical runners agree, but another processor can change single answers. The four runs,
on two processor types, gave the same 61 complete and nine false answers. In an
[earlier run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51923269503) with seven different
unanswerable questions, one of four jobs, on another processor type, completed 62.

**Nine of 60 unanswerable questions got an answer.** The model quotes a real rule that
does not answer the question, for example the title release of a car loan for a question
about a mortgage. With the first 20 questions alone, the result was one of 20, which hid
the problem.

Qwen3.8-27B in 2-bit quantization answered none of the 60 and [completed 61 of 73](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51923269503).
Each question ran once, seven of them in a [separate run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51925370972). It needed 9,700 seconds for the 133 questions on the same kind of runners, against 700
to 2,100 for Qwen3.5-4B, so it needs a GPU. It has not been tested at higher precision
or on the held-out questions.

Before the outdated rules had end dates, the results were 55 or 56 of 73 and 15 of 16. Refusals did
not change. The gain depends on correct dates: the 26 rules got theirs from their own
"archived" or "superseded" label, and uploaded files have no dates. The table below
is from before that change and uses the first 20 unanswerable questions.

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

- **False answers.** Nine unanswerable questions, as described above.
- **Incomplete answers.** Four answers omit a required sentence.
- **Extra sources and refusals.** Seven or eight more answers cite a source that is not
  needed, or were refused although the documents hold the answer.

Two questions (`q80`, `q85`) were relabeled as answerable after the first run on
this corpus, because the documents say that the matter is still open. Seven of the 40 unanswerable questions
added later were replaced because a second AI model, which did not see the labels, found
them debatable.

```sh
python -m evaluation.answers --split held-out --output report.json
python -m evaluation.coverage report.json
```

The second command checks that each answer shows every required sentence.

## Retrieval

| Held-out questions | Hit@5 | Recall@5 | MRR@5 | Mean latency |
|---|---:|---:|---:|---:|
| Lexical | 87.5% | 84.4% | 0.771 | 0.40 ms |
| MiniLM vectors | 100% | 100% | 0.969 | 11.54 ms |
| MiniLM vectors + cross-encoder | 100% | 100% | 0.911 | 102.14 ms |

| Development questions | Hit@5 | Recall@5 | MRR@5 | Mean latency |
|---|---:|---:|---:|---:|
| Lexical | 83.6% | 81.5% | 0.675 | 0.38 ms |
| MiniLM vectors | 93.2% | 91.8% | 0.881 | 11.26 ms |
| MiniLM vectors + cross-encoder | 100% | 99.3% | 0.963 | 86.42 ms |

Latencies come from the [original run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/51898352377). Hit@5 is the share of questions with a relevant passage
in the first five. Recall@5 is the share of all relevant passages found there.
MRR@5 uses the actual rank of the first relevant result. The scores above
were recomputed on the same splits. Each distinct copy takes up a place:
if two copies precede the first relevant result at rank three, its reciprocal
rank is 1/3. Copies of a relevant passage earn recall credit only once.

To see which questions changed, run the comparison with `--rerank` and read
`dense_reranked.evidence_changes_at_5`. Each entry lists the relevant passage
IDs that entered or left the top five for one question. Copies count as their
originals. A swap appears even when recall stays flat.

To explain a change in MRR, read `dense_reranked.first_hit_rank_changes_at_5`.
Each entry gives the question ID and the rank of the first relevant result
`before` and `after` reranking. Ranks start at 1. A `null` means no relevant
result made the top five. The list omits unchanged ranks and questions
without relevance labels.

On the held-out set, the same evidence stayed in the top five. Two questions
account for the entire MRR drop from 0.969 to 0.911. The first relevant result
fell from rank 2 to 3 for h07 and from rank 1 to 4 for h11.

On the development set, reranking brought missing evidence into the top five
for q04, q05, q10, q45, q46 and q72 without dropping any labeled evidence.
For q72, recall improved even though the first hit fell from rank 2 to 3.

```sh
python -m evaluation.retrieval --retriever compare --rerank --split held-out
```

## Merge gates

Two checks protect quality on every pull request. The quality thresholds
use development questions only. For retrieval changes, a separate parity
job compares Qdrant to the in-memory scan on identical vectors on both
splits and checks role visibility. This checks agreement between backends
without setting a quality threshold on the held-out questions. The limits record
the current results, with one complete answer to spare for
processors not measured yet. They are not targets.

| Check | Fails when |
|---|---|
| `Retrieval quality` | More than 1 of 73 questions misses a labeled passage in the reranked top five, or the required Qdrant comparison fails or is skipped on retrieval changes |
| `Answer quality` | Fewer than 60 of 73 answers are complete with exact sources, more than 4 displayed answers omit a required sentence, more than 9 of 60 unanswerable questions get an answer, or any output is malformed |

`Answer quality` splits the development questions over five machines and joins the parts
before it checks the limits. A pull request that changes nothing either check measures passes at once. When a
result improves, tighten its limit in `evaluation/coverage.py` or
`evaluation/retrieval.py`. Do not loosen a limit to make a pull request pass. The false answer limit went
from 1 of 20 to 9 of 60 when 40 questions were added, not because answers got worse.

### Claude comparison

After a merge to `master` that affects answers, a search job finds the passages for the
same questions, `Claude comparison` gives them to Claude Haiku 5.5 and writes the totals to
the run summary. The passages, prompts and measures are the same. The conditions are not
fully equal: Haiku 5.5 thinks before it answers (low effort) and has no short output limit,
Qwen does neither, and Claude Code adds a few lines of its own to each request. A code block
around the output is removed. The job log shows other malformed outputs and every development
question without a complete answer, but nothing about single held-out questions. It is not a
merge gate: the project ships with Qwen, so Qwen stays the model that `Answer quality`
checks. No Claude results are recorded yet. Claude's answers vary between runs, so
compare several before setting limits.

It runs Claude Code with the subscription token of the Claude review, so it uses the same
limits: 300 to 600 short calls per run. Only the synthetic dataset is sent. This job keeps
the token away from everything that does not need it:

- It runs only for merged code. A pull request could change the code to read the token.
- It installs no Python packages. Search and reranking run in another job without the token.
- Claude Code has no tools, runs in an empty directory and sees no other secrets of the job.
  When a call fails, only the API error code is printed, never the output.

The token is a repository secret, so anyone who can push a branch here could still write a
workflow that reads it. Pull requests from forks cannot.

## Limits

- The documents and questions were written with an AI model, and the maintainer
  has not yet reviewed every label. Real documents are longer and less regular.
- The new documents were written with the existing held-out questions known, and
  those questions have been inspected during development. The [closed exam](exam.md)
  uses questions kept outside
  the repository for that. Its results are not published here.
- With 16 answerable and four unanswerable held-out questions, small differences are noise.
- An exact quote proves where the text came from, not that it fully answers the
  question.

Earlier experiments with Qdrant at 100,000 passages and larger Qwen models are
kept in the [Git history](https://github.com/EliKiz/policy-evidence-copilot/tree/a4f224c).
