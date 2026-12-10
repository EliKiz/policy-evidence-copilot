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

    def test_rejects_invalid_labels_and_missing_split(self):
        corpus, labels = load_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
            query_file = directory / "queries.json"
            missing_split = dict(labels)
            del missing_split["split"]
            query_file.write_text(json.dumps(missing_split), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "query split"):
                load_dataset(directory)

            relevant = labels["queries"][0]["relevant_ids"][0]
            for ids, message in [
                (["missing-passage"], "Unknown relevant passage ID"),
                ([relevant, relevant], "Duplicate relevant passage ID"),
            ]:
                with self.subTest(message=message):
                    labels["queries"][0]["relevant_ids"] = ids
                    query_file.write_text(json.dumps(labels), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_dataset(directory)
