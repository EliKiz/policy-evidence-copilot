"""A passage limited to a role must not reach anyone else, on any route."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from evaluation.retrieval import load_dataset
from policy_copilot.access import allowed_roles, visible
from policy_copilot.dense_retrieval import DenseRetriever
from policy_copilot.indexing import IndexJobs
from policy_copilot.lexical import Retriever
from policy_copilot.vector_store import QdrantIndex
from policy_copilot.web_library import initial_library, restore_passages, save_snapshot

HAS_API = all(find_spec(name) for name in ("fastapi", "httpx", "multipart"))
PASSAGES = [
    {"id": "hours/v1#1", "text": "The vault opens at noon."},
    {"id": "vault/v1#1", "text": "The vault alarm is tested on Mondays.", "allowed_roles": ["security"]},
    {"id": "keys/v1#1", "text": "Two officers hold the vault keys.", "allowed_roles": ["security", "manager"]},
    {"id": "keys/v1#2", "text": "The vault keys were blue.", "allowed_roles": ["manager"], "valid_to": "2020-01-01"},
]
SEEN = {None: {"hours/v1#1"}, "teller": {"hours/v1#1"}, "manager": {"hours/v1#1", "keys/v1#1"},
        "security": {"hours/v1#1", "vault/v1#1", "keys/v1#1"}}
SECURITY, MANAGER, EDITOR = "security-key-123456", "manager-key=1234567", "editor-key-12345678"


def encoder():
    model = Mock(dimensions=2, identity={"id": "test"})
    model.encode.side_effect = lambda texts: [[1, 0]] * len(texts)
    return model


class AccessTests(unittest.TestCase):
    def test_search_returns_only_what_the_role_may_see(self):
        for dense in (DenseRetriever(PASSAGES, encoder()),
                      DenseRetriever.from_vectors(PASSAGES, encoder(), [[1, 0]] * len(PASSAGES))):
            for role, expected in SEEN.items():
                with self.subTest(role=role):
                    self.assertEqual({hit.source for hit in dense.search("vault", k=9, role=role)}, expected)
        self.assertEqual({hit.source for hit in Retriever(PASSAGES).search("vault", k=9)}, SEEN[None])

    @patch("policy_copilot.vector_store.request")
    def test_qdrant_filters_by_role_and_a_leak_or_a_loss_fails(self, request):
        request.side_effect = [{"exists": False}, {}, {}]
        index = QdrantIndex(DenseRetriever(PASSAGES, encoder()))
        self.assertEqual(request.call_args.args[1]["points"][2]["payload"]["allowed_roles"], ("security", "manager"))
        for role, roles, ids in ((None, ["everyone"], [0]), ("manager", ["everyone", "manager"], [0, 2])):
            request.side_effect = [{"points": [{"id": i, "score": 1.0} for i in ids]}]
            index.search_vector([1, 0], 9, role)
            self.assertIn({"key": "allowed_roles", "match": {"any": roles}},
                          request.call_args.args[1]["filter"]["must"])
        for k, ids in ((9, [0, 1]), (1, [1]), (9, [])):  # a leak, a leak in a full list, a loss
            request.side_effect = [{"points": [{"id": i, "score": 1.0} for i in ids]}]
            with self.subTest(k=k, ids=ids), self.assertRaises(RuntimeError):
                index.search_vector([1, 0], k)

    @patch.dict(os.environ, POLICY_SAVE_LIBRARY="0")
    def test_the_library_list_follows_the_role_with_a_queue_too(self):
        library = {"current": initial_library(Mock(), PASSAGES, True)}
        for role, names in ((None, ["hours/v1"]), ("security", ["hours/v1", "vault/v1", "keys/v1"])):
            listed = IndexJobs(Mock()).describe(library, role)["documents"]
            self.assertEqual([document["name"] for document in listed], names)

    def test_unclear_roles_stop_the_start(self):
        for roles in (None, [], "compliance", ["everyone"], ["Compliance"], [1], [""]):
            with self.subTest(roles=roles), self.assertRaisesRegex(ValueError, "rule#1"):
                allowed_roles({"id": "rule#1", "allowed_roles": roles})
        for field in ("allowed_role", "allowed-roles", "Allowed_Roles", "allowed_roles ", "roles"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "rule#1"):
                allowed_roles({"id": "rule#1", field: ["compliance"]})
        self.assertFalse(visible(("compliance",), None))

    def test_a_saved_library_keeps_its_roles(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            save_snapshot(path, PASSAGES)
            self.assertEqual(restore_passages(path), PASSAGES)

    def test_the_evaluation_leaves_out_limited_passages(self):
        corpus, _ = load_dataset(split="development")
        self.assertFalse([p["id"] for p in corpus["passages"] if "allowed_roles" in p])


@unittest.skipUnless(HAS_API, "Install requirements/api-test.txt")
class AccessAPITests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from policy_copilot.api import app
        from policy_copilot.model_answers import PolicyQA

        outer = self

        class Model:
            def complete(self, instruction, data, limit):
                outer.prompts.append(json.dumps(data))
                return "YES" if limit == 6 else json.dumps([s["id"] for s in data["sentences"]])

        def pipeline(passages):
            qa = PolicyQA.__new__(PolicyQA)
            qa.search = DenseRetriever(passages, encoder())
            qa.reranker, qa.model = Mock(), Model()
            qa.reranker.score.side_effect = lambda pairs: [0.0] * len(pairs)
            return qa

        self.prompts = []
        corpus = Path(self.enterContext(TemporaryDirectory())) / "corpus.json"
        corpus.write_text(json.dumps({"passages": PASSAGES}), encoding="utf-8")
        self.enterContext(patch.dict(os.environ, POLICY_CORPUS=str(corpus), POLICY_SAVE_LIBRARY="0",
                                     POLICY_EDITOR_KEY=EDITOR,
                                     POLICY_ROLE_KEYS=f"security={SECURITY}, manager={MANAGER}"))
        self.enterContext(patch("policy_copilot.api.PolicyQA", side_effect=pipeline))
        self.start = lambda: TestClient(app, base_url="http://localhost")
        self.client = self.enterContext(self.start())

    def test_every_route_shows_only_what_the_key_allows(self):
        for key, role in ((None, None), (SECURITY, "security"), (MANAGER, "manager")):
            with self.subTest(role=role):
                self.prompts.clear()
                headers = {"Authorization": f"Bearer {key}"} if key else {}
                library = self.client.get("/api/library", headers=headers).json()
                self.assertEqual((library.get("role"), library["role_access"]), (role, True))
                question = {"question": "Who holds the vault keys?"}
                answers = [self.client.post("/v1/answers", headers=headers, json=question),
                           self.client.post("/api/ask", headers=headers,
                                            json={**question, "revision": library["revision"]})]
                for answer in answers:
                    self.assertEqual({c["source"] for c in answer.json()["citations"]}, SEEN[role])
                seen = json.dumps([library, *(a.json() for a in answers), self.prompts])
                for passage in PASSAGES:
                    hidden = passage["id"] not in SEEN[role]
                    self.assertEqual(passage["text"] not in seen, hidden)
                names = {p["id"].split("#")[0] for p in PASSAGES if p["id"] in SEEN[role]}
                # An expired passage still counts for its own role, like in the public list.
                self.assertEqual({d["name"] for d in library["documents"]}, names)

    def test_a_wrong_key_is_an_error_and_the_body_cannot_set_a_role(self):
        for header in ("Bearer wrong-key-1234567", f"Basic {SECURITY}", SECURITY, "", f"Bearer {EDITOR}"):
            for call in (lambda h: self.client.get("/api/library", headers=h),
                         lambda h: self.client.post("/v1/answers", headers=h, json={"question": "Keys?"}),
                         lambda h: self.client.post("/api/ask", headers=h, json={"question": "Keys?", "revision": "x"})):
                with self.subTest(header=header):
                    self.assertEqual(call({"Authorization": header}).status_code, 401)
        for extra in ({"role": "security"}, {"allowed_roles": ["security"]}):
            self.assertEqual(self.client.post("/v1/answers", json={"question": "Keys?", **extra}).status_code, 422)
        self.assertEqual(self.prompts, [])

    def test_a_role_key_cannot_edit_the_library(self):
        response = self.client.post("/api/library", headers={"Authorization": f"Bearer {SECURITY}"},
                                    files=[("files", ("a.txt", b"Text."))])
        self.assertEqual(response.status_code, 403)

    def test_unclear_keys_stop_the_start(self):
        for value in (f"security={SECURITY},manager={SECURITY}", f"security={EDITOR}", "security=short",
                      f"everyone={SECURITY}", f"Security={SECURITY}", SECURITY):
            with self.subTest(value=value), patch.dict(os.environ, POLICY_ROLE_KEYS=value):
                with self.assertRaises(ValueError) as error, self.start():
                    pass
                self.assertNotIn(SECURITY, str(error.exception))


if __name__ == "__main__":
    unittest.main()
