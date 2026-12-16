import unittest
from unittest.mock import patch

from benchmark_scale import passages, summarize, wait_for_graph


class ScaleTests(unittest.TestCase):
    def test_nested_synthetic_corpora_keep_the_original_passages(self):
        small, large = passages(1000), passages(10000)
        self.assertEqual(len(small), 1000)
        self.assertEqual(small, large[:1000])
        self.assertEqual(len(set(key for key, _ in large)), 10000)
        self.assertEqual(len(set(text for _, text in large)), 10000)

    def test_overlap_is_not_relevance_and_unanswerable_queries_are_timed(self):
        queries = [("development", {"relevant_ids": [1]}),
                   ("held-out", {"relevant_ids": [0]}),
                   ("held-out", {"relevant_ids": []})]
        reference = [list(range(20))] * 3
        results = [list(range(1, 21))] * 3
        report = summarize(queries, results, reference, [1, 2, 9])
        self.assertEqual(report["median_ms"], 2)
        self.assertEqual(report["p95_ms"], 9)
        self.assertAlmostEqual(report["overlap_at_5"], 0.8)
        self.assertAlmostEqual(report["overlap_at_20"], 0.95)
        self.assertEqual(report["development"]["hit_at_5"], 1)
        self.assertEqual(report["held-out"]["hit_at_5"], 0)

    @patch("benchmark_scale.sleep")
    @patch("benchmark_scale.call")
    def test_green_without_full_index_is_insufficient(self, call, sleep):
        ready = {"status": "green", "points_count": 1000, "indexed_vectors_count": 1000}
        call.side_effect = [dict(ready, indexed_vectors_count=0), dict(ready, status="yellow"), ready]
        self.assertEqual(wait_for_graph("test", 1000), 1000)
        self.assertEqual(sleep.call_count, 2)
