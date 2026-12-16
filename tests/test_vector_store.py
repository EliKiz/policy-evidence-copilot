import unittest
from unittest.mock import Mock, patch

from dense_retrieval import DenseRetriever
from vector_store import QdrantIndex


class VectorStoreTests(unittest.TestCase):
    @patch("vector_store.request")
    def test_exact_lookup_maps_ids_and_replays_the_index(self, request):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.side_effect = [[[1, 0], [0, 1]], [[0, 1]]]
        dense = DenseRetriever([{"id": "a", "text": "first"}, {"id": "b", "text": "second"}], encoder)
        request.side_effect = [{"exists": True}, {}, {"points": [{"id": 1, "score": 1.0}]},
                               {"points": []}]
        dense.index = QdrantIndex(dense)
        self.assertEqual(request.call_args.args[1]["points"][1], {"id": 1, "vector": (0, 1)})
        hit, = dense.search("question", k=1)
        self.assertEqual((hit.source, hit.text), ("b", "second"))
        self.assertTrue(request.call_args.args[1]["params"]["exact"])
        with self.assertRaises(RuntimeError):
            dense.index.search_vector([0, 1], 1)
