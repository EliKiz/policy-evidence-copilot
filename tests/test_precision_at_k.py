import unittest

from retrieval_metrics import precision_at_k


class PrecisionAtKTests(unittest.TestCase):
    def test_counts_relevant_chunks_in_the_first_k(self):
        self.assertEqual(precision_at_k(["a", "x", "b", "y"], ["a", "b"], k=4), 0.5)

    def test_divides_by_k_not_by_the_number_of_relevant_chunks(self):
        self.assertEqual(precision_at_k(["a"], ["a", "b", "c"], k=5), 0.2)

    def test_duplicates_count_once(self):
        self.assertEqual(precision_at_k(["a", "a", "a"], ["a"], k=3), 1 / 3)

    def test_ignores_results_after_k(self):
        self.assertEqual(precision_at_k(["x", "a"], ["a"], k=1), 0.0)

    def test_empty_ranking_scores_zero(self):
        self.assertEqual(precision_at_k([], ["a"], k=5), 0.0)
        self.assertEqual(precision_at_k(["a"], [], k=5), 0.0)

    def test_rejects_invalid_input(self):
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                precision_at_k(["a"], ["a"], k=k)
        with self.assertRaises(ValueError):
            precision_at_k("abc", ["a"])
        with self.assertRaises(ValueError):
            precision_at_k(["a"], "a")


if __name__ == "__main__":
    unittest.main()
