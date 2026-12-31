Ask a question about a policy and check the exact sentences used in the answer. Each quote includes its source location. The web workspace shows the answer and its sources. The `/api/ask` endpoint also returns the top five passages before and after reranking.

### Try two questions

You need Docker with Compose v2, about 8 GB of memory for Docker and several GB of disk space. The answer model alone is a 2.7 GB download. Clone the repository or unpack the source archive below, then run:

```sh
docker compose up --build --wait --wait-timeout 900
```

Open [the local workspace](http://127.0.0.1:8000) after the first model download. The demo contains 299 public passages from Riverglass, a fictional bank.

1. *I misplaced my debit card at home. Can I turn off spending and switch it back on?* Check the quoted rule for locking and unlocking the card.
2. *What monthly fee will I pay for international card purchases?* The documents do not specify this fee. The expected response is a refusal.

[Set an editor key](https://github.com/EliKiz/policy-evidence-copilot/blob/f608a71fe2043476b1730f8667da60c5ae4b0dcc/docs/usage.md#readers-and-editors) to try your own synthetic PDF, Markdown or text documents. Stop the services with `docker compose down`.

### What ships

- **Exact quotes or a refusal.** MiniLM finds 20 passages, a cross-encoder keeps the best five and Qwen3.5-4B selects sentences. A second call checks whether they answer the question. The app then copies the text word for word.
- **GPT-6 Luna instead of Qwen, optional.** `bash start_luna.sh` runs the same app for one person through a ChatGPT sign-in, without an API key. OpenAI then receives the question, the matching excerpts and sometimes their source names, so use synthetic data only. [Set it up](https://github.com/EliKiz/policy-evidence-copilot/blob/f608a71fe2043476b1730f8667da60c5ae4b0dcc/docs/usage.md#personal-workspace-with-gpt-6-luna).
- **Documents for one role.** Search leaves out rules that the reader may not see, before the model gets any text. A reader enters a role key to see them.
- **Outdated rules stay out.** Rules past their end date are skipped.
- **Your own documents.** An editor can upload PDF, Markdown and text files. With Docker Compose, a Redis worker indexes them while the old library keeps answering. Scanned pages that need OCR are listed. Everyone can read an uploaded file: roles and end dates apply only to the library loaded at startup.
- **Personal data check.** Questions with recognized personal data, such as a card number or an email address, are blocked before the search. The check misses some, so it is a safety net and not a guarantee.
- **Traces and ratings, optional.** A self-hosted Langfuse shows every step of an answer. Readers can rate answers with fixed reasons.
- **Quality gates.** Required checks block a pull request that makes search or answers worse than fixed limits. Questions kept outside the repository serve as a closed exam. Its results are not published.
- **One command to judge a new model.** `python3 -m evaluation.compare` tests a new Claude or GPT model against the current one, by default GPT-6 Luna. If it does well on the development questions, two models from different vendors write a fresh exam and check each other's labels, and a rule fixed in advance decides. [How it works](https://github.com/EliKiz/policy-evidence-copilot/blob/f608a71fe2043476b1730f8667da60c5ae4b0dcc/docs/exam.md#compare-a-new-model).

The changes since the first complete version are listed in pull requests [#77 to #106](https://github.com/EliKiz/policy-evidence-copilot/pulls?q=is%3Apr+is%3Amerged).

### Retrieval on the same questions

| Answerable questions | Hit@5 before → after | Recall@5 before → after | MRR@5 before → after |
| --- | --- | --- | --- |
| Development (73) | 93.2% → 100% | 91.8% → 99.3% | 0.881 → 0.963 |
| Held-out (16) | 100% → 100% | 100% → 100% | 0.969 → 0.911 |

Reranking found missing evidence on the development set. On the smaller held-out set it moved some relevant passages lower. Both sets have been seen during development and serve as regression checks.

### Answer quality and limits

The [Qwen run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52922680650/job/163849965770) produced complete answers with the right sources on 62 of 73 development questions and all 16 held-out questions. It correctly refused 51 of 60 unanswerable development questions and all 4 unanswerable held-out questions. No malformed outputs were recorded. These numbers are for Qwen. The automated checks do not run GPT-6 Luna.

**Nine unsupported Qwen answers remain on the development set.** A real quote can describe the wrong product. The public exam also retains a known retrieval miss on x01. The relevant passages ranked 28th and 29th, outside the 20 candidates. The refusal on x02 and the exact citation on x03 both passed. Use this demo locally with synthetic data and check the cited policy before relying on an answer.

### Verification

[Python 3.11–3.13](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52942321690) each reported 298 passes and one opt-in model test skipped. [Docker Compose and Chromium](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52922680464/job/163846312685) exercised the running app. [Qdrant parity](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52900267035/job/163773132809) matched the local top five and relevant candidates on both splits. Four role-restricted passages were checked separately.

[Release candidate](https://github.com/EliKiz/policy-evidence-copilot/commit/f608a71fe2043476b1730f8667da60c5ae4b0dcc) · [Evaluation method](https://github.com/EliKiz/policy-evidence-copilot/blob/f608a71fe2043476b1730f8667da60c5ae4b0dcc/docs/evaluation.md) · [Public example](https://github.com/EliKiz/policy-evidence-copilot/blob/f608a71fe2043476b1730f8667da60c5ae4b0dcc/docs/exam-example.json)

Development was AI-assisted with Codex and Claude Code. An automated Claude review approved each fix.
