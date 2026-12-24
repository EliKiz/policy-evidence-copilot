import json
from pathlib import Path
import tempfile
import unittest

from policy_copilot.dense_retrieval import DenseRetriever


DOCUMENTS = [
    {"id": "capital", "text": "The capital is a large city."},
    {"id": "card", "text": "Cancel and replace a stolen bank card."},
    {"id": "travel", "text": "A ticket is required to board."},
]


class FixtureEncoder:
    dimensions = 2

    def __init__(self, revision="1"):
        self.identity = {"id": "test-fixture", "revision": revision}
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = {
            DOCUMENTS[0]["text"]: [4, 3],
            DOCUMENTS[1]["text"]: [1, 0],
            DOCUMENTS[2]["text"]: [8, 6],
            "My wallet went missing.": [0.2, 0],
            "New city text": [0, 1],
            "zero": [0, 0],
            "wrong dimension": [1, 0, 0],
        }
        return [vectors[text] for text in texts]


class DenseRetrievalTests(unittest.TestCase):
    def test_cosine_ranks_signal_over_vector_magnitude_and_preserves_sources(self):
        retriever = DenseRetriever(DOCUMENTS, FixtureEncoder())
        hits = retriever.search("My wallet went missing.", k=2)
        self.assertEqual([hit.source for hit in hits], ["card", "capital"])
        self.assertEqual(hits[0].text, DOCUMENTS[1]["text"])
        self.assertAlmostEqual(hits[0].score, 1.0)
        self.assertAlmostEqual(hits[1].score, 0.8)

    def test_cache_reuse_and_invalidation_on_text_or_model_revision_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "index.json"
            DenseRetriever(DOCUMENTS, FixtureEncoder(), path)
            reused = FixtureEncoder()
            self.assertEqual(
                DenseRetriever(DOCUMENTS, reused, path).search("My wallet went missing.")[0].source,
                "card",
            )
            self.assertEqual(reused.calls, [["My wallet went missing."]])

            replacement = [{"id": "capital", "text": "New city text"}, *DOCUMENTS[1:]]
            changed = FixtureEncoder()
            DenseRetriever(replacement, changed, path)
            self.assertEqual(changed.calls[0][0], "New city text")
            revision = FixtureEncoder(revision="2")
            DenseRetriever(replacement, revision, path)
            self.assertEqual(len(revision.calls), 1)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["model"]["revision"], "2")

    def test_invalid_cache_is_rebuilt_and_invalid_query_vectors_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            DenseRetriever(DOCUMENTS, FixtureEncoder(), path)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["vectors"][0] = [1, 0, 1]
            path.write_text(json.dumps(data), encoding="utf-8")
            retriever = DenseRetriever(DOCUMENTS, FixtureEncoder(), path)
            self.assertEqual(retriever.metadata["dimensions"], 2)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["vectors"][0], [0.8, 0.6])
            for question, message in (("zero", "nonzero"), ("wrong dimension", "dimension")):
                with self.subTest(question=question), self.assertRaisesRegex(ValueError, message):
                    retriever.search(question)
