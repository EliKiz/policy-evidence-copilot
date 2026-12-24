import unittest

from evaluation.retrieval import load_dataset
from policy_copilot.lexical import Retriever


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        corpus, _ = load_dataset()
        self.passages = corpus["passages"]
        self.retriever = Retriever(self.passages)

    def test_best_match_is_first(self):
        self.assertEqual(self.retriever.search("unexpired passport")[0].source, "riverglass/identity/v1#1")

    def test_quotes_are_exact(self):
        originals = {passage["id"]: passage["text"] for passage in self.passages}
        hits = self.retriever.search("debit card")
        self.assertTrue(hits)
        for hit in hits:
            self.assertEqual(hit.text, originals[hit.source])

    def test_unknown_or_empty_question_has_no_hits(self):
        self.assertEqual(self.retriever.search("cryptocurrency pricing"), [])
        self.assertEqual(self.retriever.search(""), [])

    def test_empty_corpus(self):
        self.assertEqual(Retriever([]).search("card"), [])

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            Retriever([{"id": "x", "text": "a"}] * 2)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            self.retriever.search("card", k=0)

    def test_limit(self):
        self.assertEqual(len(self.retriever.search("card", k=1)), 1)


if __name__ == "__main__":
    unittest.main()
