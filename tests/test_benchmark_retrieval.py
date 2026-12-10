import json
from pathlib import Path
import tempfile
import unittest

from benchmark_retrieval import evaluate, load_dataset


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_report_separates_ranking_from_unanswerable_candidates(self):
        result = evaluate()
        self.assertEqual(result["split"], "development")
        self.assertGreater(result["passage_count"], 20)
        answerable = [query for query in result["queries"] if query["relevant_ids"]]
        unanswerable = [query for query in result["queries"] if not query["relevant_ids"]]
        self.assertTrue(any(len(query["relevant_ids"]) > 1 for query in answerable))
        self.assertTrue(unanswerable)
        for query in unanswerable:
            self.assertNotIn("hit_at_5", query)
        self.assertEqual(result["answerable_count"], len(answerable))
        self.assertEqual(result["unanswerable_count"], len(unanswerable))
        self.assertEqual(
            result["unanswerable_with_candidates"],
            sum(query["has_candidates"] for query in unanswerable),
        )

    def test_rejects_a_label_pointing_to_a_missing_passage(self):
        corpus, labels = load_dataset()
        labels["queries"][0]["relevant_ids"] = ["missing-passage"]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
            (directory / "queries.json").write_text(json.dumps(labels), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown relevant passage ID"):
                load_dataset(directory)
