Ask a question about a policy and check the exact sentences used in the answer. Each quote includes its source location. The web workspace shows the answer and its sources. The API also returns the top five passages before and after reranking.

### Try two questions

```sh
docker compose up --build --wait --wait-timeout 900
```

Open [the local workspace](http://127.0.0.1:8000) after the first model download. The demo contains 299 public passages from Riverglass, a fictional bank.

1. *I misplaced my debit card at home. Can I turn off spending and switch it back on?* Check the quoted rule for locking and unlocking the card.
2. *What monthly fee will I pay for international card purchases?* The documents do not specify this fee. The expected response is a refusal.

[Set an editor key](https://github.com/EliKiz/policy-evidence-copilot/blob/d6f1785fe6a5c428d04852a9f0336b25570b5ef2/docs/usage.md#readers-and-editors) to try your own synthetic PDF, Markdown or text documents. Stop the services with `docker compose down`.

### What ships

- FastAPI serves the workspace and API. MiniLM retrieves 20 candidates, a cross-encoder reranks them and Qwen3.5-4B selects sentences from the first five. A second model call checks support before the app copies the text verbatim.
- Qdrant searches the sample corpus. A Redis worker indexes uploads while the old library stays available. Uploaded documents use in-memory search with optional local snapshots.
- The correct source stays attached when different products share a sentence. Updating the library during a request invalidates the old answer and rating. #78 #79 #91
- Draft questions survive slow responses. The workspace follows consecutive uploads and reports PDF pages that require OCR. Partial and overdue jobs preserve the previous library. #85 #86 #88 #92 #94
- The exam tracks malformed output, quotes, multiline sentences and an explicit positive control. MRR@5 counts the actual position of the first relevant passage. #81 #83 #84 #95
- Retrieval changes require a Qdrant comparison. The search adapter checks IDs, dates, roles and similarity scores. #82 #87 #93
- Claude reviews verified text renames and checks the current approval after publishing its verdict. Dismissal handling is asynchronous, so the live review still matters at merge time. #77 #80 #89 #90

### Retrieval on the same questions

| Answerable questions | Hit@5 before → after | Recall@5 before → after | MRR@5 before → after |
| --- | --- | --- | --- |
| Development (73) | 93.2% → 100% | 91.8% → 99.3% | 0.881 → 0.963 |
| Held-out (16) | 100% → 100% | 100% → 100% | 0.969 → 0.911 |

Reranking found missing evidence on the development set. On the smaller held-out set it moved some relevant passages lower. Both sets have been seen during development and serve as regression checks.

### Answer quality and limits

The [Qwen run](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52706766739/job/163123149982) produced complete answers with the right sources on 62 of 73 development questions and all 16 held-out questions. It correctly refused 51 of 60 unanswerable development questions and all 4 unanswerable held-out questions. No malformed outputs were recorded.

**Nine unsupported answers remain on the development set.** A real quote can describe the wrong product. The public exam also retains a known retrieval miss on x01. The relevant passages ranked 28th and 29th, outside the 20 candidates. The refusal on x02 and the exact citation on x03 both passed. Use this demo locally with synthetic data and check the cited policy before relying on an answer.

### Verification

[Python 3.11–3.13](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52708175320) each reported 258 passes and one opt-in model test skipped. [Docker Compose and Chromium](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52708175408/job/163123599352) exercised the running app. [Qdrant parity](https://github.com/EliKiz/policy-evidence-copilot/actions/runs/52705379013/job/163114522248) matched the local top five and relevant candidates on both splits. Four role-restricted passages were checked separately.

[Release candidate](https://github.com/EliKiz/policy-evidence-copilot/commit/d6f1785fe6a5c428d04852a9f0336b25570b5ef2) · [Evaluation method](https://github.com/EliKiz/policy-evidence-copilot/blob/d6f1785fe6a5c428d04852a9f0336b25570b5ef2/docs/evaluation.md) · [Public example](https://github.com/EliKiz/policy-evidence-copilot/blob/d6f1785fe6a5c428d04852a9f0336b25570b5ef2/docs/exam-example.json)

Development was AI-assisted with Codex. Claude reviewed each fix. A separate Astra 6.3 review checked the local demo and regression cases.
