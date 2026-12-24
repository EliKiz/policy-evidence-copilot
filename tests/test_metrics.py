import unittest

from evaluate import evaluate
from retrieval_metrics import ranking_metrics, summarize_rankings, wilson_interval


class RankingMetricsTests(unittest.TestCase):
    def test_evaluation_reports_rankings_and_absences(self):
        result = evaluate()
        self.assertEqual(result["fixture_cases"], 5)
        for metric in ("hit_at_5", "recall_at_5", "mrr_at_5", "candidate_recall_at_20"):
            with self.subTest(metric=metric):
                self.assertEqual(result[metric], 1.0)
        self.assertEqual(result["false_evidence_rate"], 0.0)

    def test_fifth_result_counts_but_sixth_does_not(self):
        ranked = ["a", "b", "c", "d", "e", "f"]
        self.assertEqual(ranking_metrics(ranked, ["e"])["hit_at_5"], 1)
        self.assertEqual(ranking_metrics(ranked, ["f"])["hit_at_5"], 0)
        self.assertEqual(ranking_metrics(ranked, ["f"])["reciprocal_rank_at_5"], 0.0)

    def test_multiple_relevant_chunks_distinguish_hit_and_recall(self):
        result = ranking_metrics(["a", "x"], ["a", "b"])
        self.assertEqual(result["hit_at_5"], 1)
        self.assertEqual(result["recall_at_5"], 0.5)

    def test_duplicates_do_not_inflate_recall(self):
        self.assertEqual(ranking_metrics(["a"] * 5, ["a", "b"])["recall_at_5"], 0.5)

    def test_duplicate_predictions_do_not_consume_top_five_slots(self):
        result = ranking_metrics(["x"] * 5 + ["a", "b"], ["a", "b"])
        self.assertEqual(result["recall_at_5"], 1.0)
        self.assertEqual(result["reciprocal_rank_at_5"], 0.5)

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
        for invalid in (0, 2.5, True):
            with self.subTest(k=invalid), self.assertRaises(ValueError):
                ranking_metrics(["a"], ["a"], k=invalid)

    def test_wilson_interval(self):
        low, high = wilson_interval(0, 9)
        self.assertEqual(low, 0)
        self.assertAlmostEqual(high, 0.2992, places=3)
        low, high = wilson_interval(25, 32)
        self.assertAlmostEqual(low, 0.6125, places=3)
        self.assertAlmostEqual(high, 0.8898, places=3)
        for successes, total in ((1, 0), (3, 2), (-1, 2)):
            with self.subTest(successes=successes), self.assertRaises(ValueError):
                wilson_interval(successes, total)

    def test_scalar_id_collections_rejected(self):
        for ranked, relevant in (("chunk", ["chunk"]), (["chunk"], "chunk")):
            with self.subTest(ranked=ranked, relevant=relevant), self.assertRaises(ValueError):
                ranking_metrics(ranked, relevant)

    def test_mean_scores_and_candidate_cutoff(self):
        distractors = [f"unrelated-{i}" for i in range(20)]
        result = summarize_rankings([
            (["x", "a"], ["a", "b"], ["a", "b"]),
            (["x"], ["c"], [*distractors, "c"]),
        ], k=3)
        self.assertEqual(result, {"hit_at_3": 0.5, "recall_at_3": 0.25,
                                  "mrr_at_3": 0.25, "candidate_recall_at_20": 0.5})
