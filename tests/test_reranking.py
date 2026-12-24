import unittest
from unittest.mock import Mock

from policy_copilot.lexical import Hit
from policy_copilot.reranking import rerank_hits


class RerankingTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [Hit("a", "First passage", 0.9),
                           Hit("b", "Second passage", 0.8),
                           Hit("c", "Third passage", 0.5)]

    def test_preserves_original_hits_and_dense_order_on_ties(self):
        scorer = Mock()
        scorer.score.return_value = [-3.0, 4.0, 4.0]

        ranked = rerank_hits("Which applies?", self.candidates, scorer)

        self.assertEqual(ranked, [self.candidates[1], self.candidates[2], self.candidates[0]])
        scorer.score.assert_called_once_with([("Which applies?", hit.text) for hit in self.candidates])

    def test_skips_scoring_when_there_are_no_candidates(self):
        scorer = Mock()
        self.assertEqual(rerank_hits("Which applies?", [], scorer), [])
        scorer.score.assert_not_called()

    def test_rejects_missing_and_nonfinite_scores(self):
        for scores in ([1.0, 2.0], [1.0, 2.0, float("nan")], [1.0, 2.0, float("inf")]):
            with self.subTest(scores=scores):
                scorer = Mock()
                scorer.score.return_value = scores
                with self.assertRaisesRegex(ValueError, "one finite score per candidate"):
                    rerank_hits("Which applies?", self.candidates, scorer)
