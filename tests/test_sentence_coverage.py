import unittest

from evaluation.retrieval import load_dataset
from evaluation.coverage import audit, check_development


def fixture(split="development"):
    corpus, labels = load_dataset(split=split)
    docs = {p["id"]: p["text"] for p in corpus["passages"]}
    rows = []
    for case in labels["queries"]:
        ids = case["relevant_ids"]
        rows.append({**case, "status": "answered" if ids else "abstained",
                     "citations": [{"source": k, "quote": docs[k]} for k in ids],
                     "answer": "\n".join(f"{docs[k]} [{k}]" for k in ids)})
    return {"dataset": labels["version"], "split": split, "queries": rows}


class SentenceCoverageTests(unittest.TestCase):
    def test_all_answerable_cases_are_labeled_and_full_passages_count(self):
        for split, count in [("development", 23), ("held-out", 21)]:
            result = audit(fixture(split))
            self.assertEqual(result["answerable"], 16)
            self.assertEqual(result["complete"], 16)
            self.assertEqual(result["covered_sentences"], count)
            self.assertEqual(result["required_sentences"], count)

    def test_citation_metadata_does_not_supply_a_missing_sentence(self):
        report = fixture()
        row = next(q for q in report["queries"] if q["id"] == "q04")
        citation = row["citations"][0]
        first, second = citation["quote"].split(". ")
        line = f"{first}. [{citation['source']}]"
        row["answer"] = line + "\n" + line
        result = audit(report)
        self.assertEqual(result["incomplete_answers"], ["q04"])
        self.assertEqual(result["covered_sentences"], 22)
        row["answer"] += f"\n{second} [{citation['source']}]"
        self.assertEqual(audit(report)["complete"], 16)

    def test_non_answers_count_as_missing(self):
        report = fixture()
        report["queries"][0].update(status="rejected", answer="No answer", citations=[])
        result = audit(report)
        self.assertEqual(result["complete"], 15)
        self.assertEqual(result["incomplete_answers"], [])

    def test_invalid_input_cannot_inflate_coverage(self):
        for change in ("text", "quote", "source", "duplicate", "missing", "question"):
            report = fixture()
            row = report["queries"][0]
            if change == "text":
                row["answer"] = "Invented. " + row["answer"]
            elif change == "quote":
                row["citations"][0]["quote"] = "Different passage."
            elif change == "source":
                row["answer"] = "Invented. [wrong]"
            elif change == "duplicate":
                report["queries"].append(row)
            elif change == "missing":
                report["queries"].pop()
            else:
                row["question"] = "Different question?"
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit(report)

    def test_rejected_evidence_never_counts_as_rendered_coverage(self):
        report = fixture()
        row = report["queries"][3]
        source, = row["relevant_ids"]
        first, second = row["citations"][0]["quote"].split(". ")
        selected = [{"source": source, "sentence": first + "."}]
        row.update(status="rejected", answer="No answer", citations=[], reranked_top_five=[source],
                   rejection={"selected": selected, "full_passages_rechecked": False})
        result = audit(report)
        self.assertEqual(result["covered_sentences"], 21)
        self.assertEqual(result["withheld"][0]["stage"], "incomplete_evidence_rejected")
        row["rejection"]["full_passages_rechecked"] = True
        trace, = audit(report)["withheld"]
        self.assertEqual(trace["stage"], "complete_retry_rejected")
        self.assertEqual(trace["missing_at_selection"], [(source, second)])
        self.assertEqual(trace["missing_at_final_check"], [])
        selected.append({"source": source, "sentence": second})
        self.assertEqual(audit(report)["withheld"][0]["stage"], "complete_selection_rejected")
        selected[0]["sentence"] = "Not in the source."
        with self.assertRaises(ValueError):
            audit(report)

    def test_distinguishes_missing_trace_retrieval_and_empty_selection(self):
        report = fixture()
        row = report["queries"][0]
        row.update(status="abstained", reason="model_reported_unknown", answer="No answer", citations=[])
        self.assertEqual(audit(report)["withheld"][0]["stage"], "unknown")
        row["reranked_top_five"] = []
        self.assertEqual(audit(report)["withheld"][0]["stage"], "retrieval_miss")
        row["reranked_top_five"] = row["relevant_ids"]
        self.assertEqual(audit(report)["withheld"][0]["stage"], "empty_selection")
        row["reranked_top_five"] = ["unknown"]
        with self.assertRaises(ValueError):
            audit(report)

    def test_development_gate_rejects_partial_answers_even_above_the_floor(self):
        report = fixture()
        row = report["queries"][3]
        source = row["citations"][0]
        row["answer"] = source["quote"].split(". ")[0] + ". [" + source["source"] + "]"
        with self.assertRaisesRegex(ValueError, "q04"):
            check_development(audit(report))

    def test_development_gate_counts_only_complete_answers_with_exact_sources(self):
        report = fixture()
        for row in report["queries"][:3]:
            row.update(status="abstained", answer="Unknown", citations=[])
        check_development(audit(report))
        target, other = report["queries"][3:5]
        target["answer"] += "\n" + other["answer"]
        target["citations"].extend(other["citations"])
        coverage = audit(report)
        self.assertEqual(coverage["complete"], 13)
        self.assertEqual(coverage["complete_with_exact_sources"], 12)
        with self.assertRaisesRegex(ValueError, "at least 13"):
            check_development(coverage)

    def test_development_gate_rejects_a_held_out_report(self):
        with self.assertRaisesRegex(ValueError, "Expected development"):
            check_development(audit(fixture("held-out")))
