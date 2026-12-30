import unittest
from unittest.mock import Mock

from policy_copilot.lexical import Hit
from policy_copilot.model_answers import answer_from_evidence

from evaluation.retrieval import load_dataset
from evaluation.coverage import MAX_FALSE_ANSWERS, MAX_INCOMPLETE, MIN_COMPLETE, audit, check_development, rendered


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
    def test_product_citations_and_full_retries_use_the_same_sentence_boundaries(self):
        for passage, choice, sentence in [
            ("Use “Gate 1.” Go to desk 2. Show ID.", "[2]", "Go to desk 2."),
            ("2. a. Bring ID. Leave quietly.", "[1]", "2. a. Bring ID."),
            ("Open at\nnoon. Closed on Fridays.", "[1]", "Open at\nnoon."),
        ]:
            with self.subTest(passage=passage):
                model = Mock()
                model.complete.side_effect = [choice, "YES"]
                result = answer_from_evidence("Where?", [Hit("doc", passage, 1)], model)
                self.assertEqual(rendered(result, {"doc": passage}), {("doc", sentence)})
                model.complete.side_effect = [choice, "NO", "YES"]
                result = answer_from_evidence("Where?", [Hit("doc", passage, 1)], model)
                self.assertIn(("doc", sentence), rendered(result, {"doc": passage}))
                result.update(id="bad", answer="Invented.\n" + result["answer"])
                with self.assertRaises(ValueError):
                    rendered(result, {"doc": passage})

    def test_all_answerable_cases_are_labeled_and_full_passages_count(self):
        for split, answerable, count in [("development", 73, 93), ("held-out", 16, 21)]:
            result = audit(fixture(split))
            self.assertEqual(result["answerable"], answerable)
            self.assertEqual(result["complete"], answerable)
            self.assertEqual(result["covered_sentences"], count)
            self.assertEqual(result["required_sentences"], count)

    def test_a_verbatim_copy_counts_as_its_original(self):
        report = fixture()
        row = next(q for q in report["queries"] if q["id"] == "q04")
        copy, original = "riverglass/call-center-faq/v1#5", row["relevant_ids"][0]
        row["answer"] = row["answer"].replace(original, copy)
        row["citations"][0]["source"] = copy
        self.assertEqual(audit(report)["complete_with_exact_sources"], 73)
        row.update(status="abstained", reason="model_reported_unknown", citations=[], reranked_top_five=[copy])
        self.assertEqual(audit(report)["withheld"][0]["stage"], "empty_selection")

    def test_citation_metadata_does_not_supply_a_missing_sentence(self):
        report = fixture()
        row = next(q for q in report["queries"] if q["id"] == "q04")
        citation = row["citations"][0]
        first, second = citation["quote"].split(". ")
        line = f"{first}. [{citation['source']}]"
        row["answer"] = line + "\n" + line
        result = audit(report)
        self.assertEqual(result["incomplete_answers"], ["q04"])
        self.assertEqual(result["covered_sentences"], 92)
        row["answer"] += f"\n{second} [{citation['source']}]"
        self.assertEqual(audit(report)["complete"], 73)

    def test_non_answers_count_as_missing(self):
        report = fixture()
        report["queries"][0].update(status="rejected", answer="No answer", citations=[])
        result = audit(report)
        self.assertEqual(result["complete"], 72)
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
        self.assertEqual(result["covered_sentences"], 91)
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

    def test_development_gate_fails_just_past_each_recorded_result(self):
        def check(false_answers=0, unverified=0, incomplete=0, complete=MIN_COMPLETE, split="development"):
            check_development(
                {"split": "development", "false_answers": false_answers, "unverified_outputs": unverified},
                {"split": split, "incomplete_answers": ["q"] * incomplete, "complete_with_exact_sources": complete})

        check(false_answers=MAX_FALSE_ANSWERS, incomplete=MAX_INCOMPLETE)
        for change in ({"false_answers": MAX_FALSE_ANSWERS + 1}, {"incomplete": MAX_INCOMPLETE + 1},
                       {"complete": MIN_COMPLETE - 1}, {"unverified": 1}, {"split": "held-out"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(**change)

    def test_partial_and_overcited_answers_are_not_complete_with_exact_sources(self):
        report = fixture()
        partial, target, other = report["queries"][3:6]
        source = partial["citations"][0]
        partial["answer"] = source["quote"].split(". ")[0] + ". [" + source["source"] + "]"
        target["answer"] += "\n" + other["answer"]
        target["citations"].extend(other["citations"])
        coverage = audit(report)
        self.assertEqual(coverage["incomplete_answers"], ["q04"])
        self.assertEqual(coverage["complete"], 72)
        self.assertEqual(coverage["complete_with_exact_sources"], 71)
