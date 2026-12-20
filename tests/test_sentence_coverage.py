import unittest

from benchmark_retrieval import load_dataset
from sentence_coverage import audit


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
