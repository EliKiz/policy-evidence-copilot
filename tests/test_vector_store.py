import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from evaluation.qdrant_parity import require_parity
from policy_copilot.dense_retrieval import DenseRetriever
from policy_copilot.vector_store import QdrantIndex


class VectorStoreTests(unittest.TestCase):
    @patch("policy_copilot.vector_store.request")
    def test_exact_lookup_maps_ids_and_replays_the_index(self, request):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.side_effect = [[[1, 0], [0, 1]], [[0, 1]]]
        dense = DenseRetriever([{"id": "a", "text": "first"}, {"id": "b", "text": "second"}], encoder)
        request.side_effect = [{"exists": True}, {}, {"points": [{"id": 1, "score": 1.0}]},
                               {"points": []}]
        dense.index = QdrantIndex(dense)
        self.assertEqual(request.call_args.args[1]["points"][1], {
            "id": 1, "vector": (0, 1), "payload": {
                "valid_from": "1900-01-01", "valid_to": "9999-12-31", "allowed_roles": ("everyone",)}})
        hit, = dense.search("question", k=1)
        self.assertEqual((hit.source, hit.text), ("b", "second"))
        self.assertTrue(request.call_args.args[1]["params"]["exact"])
        with self.assertRaises(RuntimeError):
            dense.index.search_vector([0, 1], 1)

    @patch("policy_copilot.vector_store.request")
    def test_an_index_lost_in_a_restart_is_built_again(self, request):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.return_value = [[1, 0]]
        request.side_effect = [{"exists": True}, {}]
        index = QdrantIndex(DenseRetriever([{"id": "a", "text": "first"}], encoder))
        lost, found = HTTPError("", 404, "", None, None), {"points": [{"id": 0, "score": 1.0}]}
        request.side_effect = [lost, {"exists": False}, {}, {}, found]
        self.assertEqual(index.search_vector([1, 0], 1)[0].source, "a")
        # The upload fails halfway: the next question must not search a partial index.
        request.side_effect = [lost, {"exists": False}, {}, URLError("down")]
        with self.assertRaises(URLError):
            index.search_vector([1, 0], 1)
        request.side_effect = [{"exists": True}, {}, found]
        self.assertEqual(index.search_vector([1, 0], 1)[0].source, "a")
        request.side_effect = [HTTPError("", 500, "", None, None)]
        with self.assertRaises(HTTPError):
            index.search_vector([1, 0], 1)

    @patch("policy_copilot.vector_store.today", return_value="2026-06-01")
    @patch("policy_copilot.vector_store.request")
    def test_lookup_asks_only_for_passages_in_force(self, request, _):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.side_effect = [[[1, 0], [0, 1]], [[1, 0]]]
        dense = DenseRetriever([{"id": "old", "text": "first", "valid_to": "2024-12-31"},
                                {"id": "new", "text": "second"}], encoder)
        request.side_effect = [{"exists": False}, {}, {}, {"points": [{"id": 1, "score": 0.0}]}]
        dense.index = QdrantIndex(dense)
        self.assertEqual(request.call_args.args[1]["points"][0]["payload"]["valid_to"], "2024-12-31")
        self.assertEqual([hit.source for hit in dense.search("question", k=5)], ["new"])
        self.assertEqual(request.call_args.args[1]["filter"], {"must": [
            {"key": "valid_from", "range": {"lte": "2026-06-01"}},
            {"key": "valid_to", "range": {"gte": "2026-06-01"}},
            {"key": "allowed_roles", "match": {"any": ["everyone"]}}]})

    @patch("policy_copilot.vector_store.today", return_value="2024-12-31")
    @patch("policy_copilot.vector_store.request")
    def test_a_rule_is_still_expected_on_its_last_day(self, request, _):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.side_effect = [[[1, 0], [0, 1]]]
        dense = DenseRetriever([{"id": "last", "text": "first", "valid_to": "2024-12-31"},
                                {"id": "first", "text": "second", "valid_from": "2024-12-31"}], encoder)
        request.side_effect = [{"exists": True}, {}, {"points": [{"id": 0, "score": 1.0}, {"id": 1, "score": 0.0}]}]
        self.assertEqual(len(QdrantIndex(dense).search_vector([1, 0], 5)), 2)

    @patch("policy_copilot.vector_store.today", return_value="2026-06-01")
    @patch("policy_copilot.vector_store.request")
    def test_counts_alone_do_not_validate_point_ids_or_dates(self, request, _):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.return_value = [[1, 0], [0, 1], [1, 0], [0, 1]]
        dense = DenseRetriever([
            {"id": "a", "text": "first"}, {"id": "b", "text": "second"},
            {"id": "old", "text": "expired", "valid_to": "2026-05-31"},
            {"id": "new", "text": "future", "valid_from": "2026-06-02"},
        ], encoder)
        request.side_effect = [{"exists": True}, {}]
        index = QdrantIndex(dense)
        request.side_effect = None
        for other in (0, -1, 4, True, "1", 1.0, None, 2, 3):
            with self.subTest(other=other):
                request.return_value = {"points": [{"id": 0, "score": 1.0}, {"id": other, "score": 0.5}]}
                with self.assertRaisesRegex(RuntimeError, "validity" if other in (2, 3) else "point ID"):
                    index.search_vector([1, 0], 2)

    @patch("policy_copilot.vector_store.request")
    def test_query_rejects_non_numeric_and_non_finite_scores(self, request):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.return_value = [[1, 0]]
        request.side_effect = [{"exists": True}, {}]
        index = QdrantIndex(DenseRetriever([{"id": "a", "text": "Rule."}], encoder))
        request.side_effect = None
        for score in (None, True, "1", float("nan"), float("inf"), float("-inf")):
            with self.subTest(score=score), self.assertRaisesRegex(RuntimeError, "similarity"):
                request.return_value = {"points": [{"id": 0, "score": score}]}
                index.search_vector([1, 0], 1)
        for score in (-0.5, 0, 1):
            request.return_value = {"points": [{"id": 0, "score": score}]}
            self.assertEqual(index.search_vector([1, 0], 1)[0].score, score)

    def test_parity_checks_order_and_relevant_candidates_beyond_five(self):
        cases = [{"id": "example", "relevant_ids": ["f"]}]
        scan = [list("abcdef")]
        originals = {name: name for name in "abcdefg"} | {"copy": "f"}
        require_parity(cases, scan, scan, originals)
        require_parity(cases, scan, [[*"abcde", "copy"]], originals)
        for changed in ("bacdef", "abcdeg"):
            with self.assertRaisesRegex(SystemExit, "example"):
                require_parity(cases, scan, [list(changed)], originals)
