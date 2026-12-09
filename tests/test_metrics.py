import unittest

from retrieval_metrics import ranking_metrics


class RankingMetricsTests(unittest.TestCase):
    def test_fifth_result_counts_but_sixth_does_not(self):
        ranked = ["a", "b", "c", "d", "e", "f"]
        self.assertEqual(ranking_metrics(ranked, ["e"])["hit_at_5"], 1)
        self.assertEqual(ranking_metrics(ranked, ["f"])["hit_at_5"], 0)

    def test_multiple_relevant_chunks_distinguish_hit_and_recall(self):
        result = ranking_metrics(["a", "x"], ["a", "b"])
        self.assertEqual(result["hit_at_5"], 1)
        self.assertEqual(result["recall_at_5"], 0.5)

    def test_duplicates_do_not_inflate_recall(self):
        self.assertEqual(ranking_metrics(["a"] * 5, ["a", "b"])["recall_at_5"], 0.5)

    def test_reranking_can_change_top_five(self):
        before = ranking_metrics(["a", "b", "c", "d", "e", "f"], ["f"])
        after = ranking_metrics(["f", "a", "b", "c", "d", "e"], ["f"])
        self.assertEqual(before["hit_at_5"], 0)
        self.assertEqual(after["hit_at_5"], 1)

    def test_empty_predictions(self):
        self.assertEqual(ranking_metrics([], ["a"])["recall_at_5"], 0)

    def test_reciprocal_rank(self):
        self.assertEqual(ranking_metrics(["x", "a"], ["a"])["reciprocal_rank_at_5"], 0.5)

    def test_unanswerable_and_invalid_cutoff_rejected(self):
        with self.assertRaises(ValueError):
            ranking_metrics(["a"], [])
        with self.assertRaises(ValueError):
            ranking_metrics(["a"], ["a"], k=0)
