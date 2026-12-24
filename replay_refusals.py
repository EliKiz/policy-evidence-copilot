"""Offline counterfactuals for synthetic Riverglass refusals."""

from collections import Counter
import json

from copilot import Hit
from model_answers import answer_from_evidence
from sentence_coverage import LABELS, audit, rendered


def replay(report, passages, model):
    audit(report)
    docs = {p["id"]: p["text"] for p in passages}
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    results = []
    counts = {"dense": Counter(), "reranked": Counter()}
    for row in report["queries"]:
        if row["status"] not in ("rejected", "abstained"):
            continue
        trials = {}
        outcomes = {}
        for method in counts:
            ranking = row[method + "_top_five"]
            if not isinstance(ranking, list) or not ranking or ranking[0] not in docs:
                raise ValueError(f"Missing {method} leader for {row['id']}")
            source = ranking[0]
            if source not in trials:
                # No ranking consensus shortcut. Only the question and one hit reach the model.
                hit = Hit(source, docs[source], 0.0)
                trials[source] = answer_from_evidence(row["question"], [hit], model)
            result = trials[source]
            status = result["status"]
            if status == "answered":
                actual = rendered({"id": row["id"], **result}, docs)
                if not row["relevant_ids"]:
                    status = "false_answer"
                elif {key for key, _ in actual} != set(row["relevant_ids"]):
                    status = "source_mismatch"
                else:
                    required = {(key, sentence) for key, items in labels[row["id"]].items()
                                for sentence in items}
                    status = "complete" if required <= actual else "incomplete"
            counts[method][status] += 1
            outcomes[method] = {"source": source, "outcome": status, **result}
        results.append({"id": row["id"], "answerable": bool(row["relevant_ids"]),
                        "original": row["status"], "trials": outcomes})
    return {"dataset": report["dataset"], "split": report["split"], "model": report["model"],
            "answerable_refusals": sum(r["answerable"] for r in results),
            "unanswerable_refusals": sum(not r["answerable"] for r in results),
            "counts": counts, "queries": results}
