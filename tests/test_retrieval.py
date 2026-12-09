import unittest
from copilot import Retriever, load

class RetrievalTests(unittest.TestCase):
    def test_identity_is_first(self):
        self.assertEqual(load().search("proof of address")[0].source, "synthetic/identity/v1#1")

    def test_citations_are_exact(self):
        r = load()
        originals = {d["id"]: d["text"] for d in r.documents}
        for hit in r.answer("card application")["evidence"]:
            self.assertEqual(hit["quote"], originals[hit["source"]])

    def test_unknown_abstains(self):
        self.assertEqual(load().answer("cryptocurrency pricing")["status"], "abstained")

    def test_empty_abstains(self):
        self.assertEqual(load().answer("")["evidence"], [])

    def test_empty_corpus(self):
        self.assertEqual(Retriever([]).search("card"), [])

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            Retriever([{"id": "x", "text": "a"}] * 2)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            load().search("card", k=0)

    def test_limit(self):
        self.assertEqual(len(load().search("document", k=1)), 1)

if __name__ == "__main__":
    unittest.main()
