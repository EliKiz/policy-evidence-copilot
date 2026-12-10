"""Small regression fixture, not a held-out quality benchmark."""
import json
from copilot import load
from retrieval_metrics import summarize_rankings

CASES = [
    ("proof of address", "synthetic/identity/v1#1"),
    ("card applications", "synthetic/card/v1#1"),
    ("human reviewer", "synthetic/escalation/v1#1"),
    ("cryptocurrency pricing", None),
    ("", None),
]

def evaluate():
    r = load()
    answerable = []
    negatives = false_evidence = 0
    for question, expected in CASES:
        ids = [h.source for h in r.search(question, k=20)]
        if expected is None:
            negatives += 1
            false_evidence += bool(ids)
        else:
            answerable.append((ids, [expected], ids))
    legacy = summarize_rankings(answerable, k=3)
    return {"fixture_cases": len(CASES), "recall_at_3": legacy["recall_at_3"],
            "mrr_at_3": legacy["mrr_at_3"], **summarize_rankings(answerable),
            "false_evidence_rate": false_evidence / negatives,
            "note": "Development regression fixtures; not held-out or production evidence."}

if __name__ == "__main__":
    result = evaluate()
    print(json.dumps(result, indent=2))
    if result["recall_at_3"] < 1 or result["mrr_at_3"] < 1 or result["false_evidence_rate"] > 0:
        raise SystemExit(1)
