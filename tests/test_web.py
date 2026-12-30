"""Offline HTTP tests for the local web interface. No model downloads required."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from io import StringIO
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

HAS_API = all(find_spec(name) for name in ("fastapi", "httpx", "multipart"))
if HAS_API:
    from fastapi.testclient import TestClient
    from policy_copilot.api import app
    from policy_copilot.dense_retrieval import DenseRetriever
    from policy_copilot.model_answers import PolicyQA
    from policy_copilot.web_library import MAX_FILE_BYTES


EDITOR_KEY = "test-editor-key-1234"
EDITOR = {"Authorization": f"Bearer {EDITOR_KEY}"}


class Encoder:
    dimensions = 2
    identity = {"id": "test"}

    def encode(self, texts):
        return [[1.0, 0.1] if "library" in text.lower() else [0.1, 1.0] for text in texts]


class Reranker:
    def score(self, pairs):
        return list(range(len(pairs)))


class Model:
    def complete(self, instruction, data, limit):
        return "[]"


def fake_qa(passages):
    qa = PolicyQA.__new__(PolicyQA)
    qa.search = DenseRetriever(passages, Encoder())
    qa.reranker = Reranker()
    qa.model = Model()
    return qa


@unittest.skipUnless(HAS_API, "Install requirements/api-test.txt")
class WebTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        corpus = root / "corpus.json"
        self.passages = [{"id": "sample#1", "text": "The library opens at noon."}]
        corpus.write_text(json.dumps({"passages": self.passages}), encoding="utf-8")
        self.enterContext(patch.dict(os.environ, POLICY_CORPUS=str(corpus), POLICY_SAVE_LIBRARY="0",
                                     POLICY_EDITOR_KEY=EDITOR_KEY))
        self.factory = self.enterContext(patch("policy_copilot.api.PolicyQA", side_effect=fake_qa))
        self.client = self.enterContext(TestClient(app, base_url="http://localhost", raise_server_exceptions=False))

    def library(self):
        return self.client.get("/api/library").json()

    def upload(self, files, headers=EDITOR):
        return self.client.post("/api/library", headers=headers, files=[("files", (name, data)) for name, data in files])

    def ask(self, revision, question="When does the library open?"):
        return self.client.post("/api/ask", json={"question": question, "revision": revision})

    def test_restart_restores_only_opted_in_workspace_and_rebuilds_search(self):
        from contextlib import chdir
        with TemporaryDirectory() as directory, chdir(directory):
            path = Path(".rag-cache/workspace-v1.json")
            files = [("z guide.md", b"The library opens at nine."), ("a.txt", b"Open daily.")]
            self.assertEqual(self.upload(files).status_code, 200)
            self.assertFalse(path.exists())
            with patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
                saved = self.upload(files).json()
                with TestClient(app) as restarted:
                    current = restarted.get("/api/library").json()
                    self.assertEqual(current["documents"], saved["documents"])
                    self.assertNotEqual(current["revision"], saved["revision"])
                    result = restarted.post("/api/ask", json={
                        "question": "library?", "revision": current["revision"]
                    }).json()
                    self.assertEqual(result["before"][0], {
                        "source": "z%20guide.md#L1-C0", "quote": "The library opens at nine."
                    })
            with TestClient(app) as ephemeral:
                self.assertEqual(ephemeral.get("/api/library").json()["documents"][0]["name"], "sample")

    def test_snapshot_write_failure_preserves_both_versions(self):
        from contextlib import chdir
        with TemporaryDirectory() as directory, chdir(directory), patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
            current = self.upload([("original.md", b"Original")]).json()
            path = Path(".rag-cache/workspace-v1.json")
            previous = path.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError("disk full")):
                result = self.upload([("new.md", b"New")])
            self.assertEqual(result.status_code, 500)
            self.assertEqual(self.library(), current)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_damaged_snapshot_blocks_startup_without_overwrite(self):
        from contextlib import chdir
        with TemporaryDirectory() as directory, chdir(directory), patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
            path = Path(".rag-cache/workspace-v1.json")
            path.parent.mkdir()
            path.write_text('{"version":1,"passages":[]}')
            with self.assertRaisesRegex(ValueError, "snapshot"), TestClient(app):
                self.fail("Invalid snapshot accepted")
            self.assertTrue(path.exists())

    def test_initial_and_custom_corpora_and_stale_revision(self):
        initial = self.library()
        self.assertFalse(initial["demo"])
        self.assertEqual(initial["documents"], [{"name": "sample", "chunks": 1}])
        response = self.upload([("école.md", b"The library opens at nine."),
                                ("other.txt", b"The office closes at five.")])
        self.assertEqual(response.status_code, 200, response.text)
        current = response.json()
        self.assertEqual(current, self.library())
        self.assertNotEqual(initial["revision"], current["revision"])
        self.assertEqual(current["documents"], [{"name": "école.md", "chunks": 1},
                                                 {"name": "other.txt", "chunks": 1}])
        self.assertEqual(self.ask(initial["revision"]).status_code, 409)
        result = self.ask(current["revision"])
        self.assertEqual(result.status_code, 200, result.text)
        data = result.json()
        self.assertEqual(data["status"], "abstained")
        self.assertEqual(len(data["before"]), 2)
        self.assertEqual(data["after"], list(reversed(data["before"])))
        self.assertIn("école.md", str(data["before"]).replace("%C3%A9", "é"))
        self.factory.assert_called_once()
        # The versioned API still serves the startup corpus.
        self.assertEqual(self.client.post("/v1/answers", json={"question": "library?"}).status_code, 200)

    def test_invalid_uploads_leave_library_unchanged(self):
        original = self.library()
        cases = [
            [("../escape.txt", b"secret")],
            [("a.txt", b"")],
            [("a.txt", b"   ")],
            [("a.txt", b"one"), ("A.TXT", b"two")],
            [("a.exe", b"data")],
            [("large.txt", b"x" * (MAX_FILE_BYTES + 1))],
            [("bad.pdf", b"not a pdf")],
            [("bad.txt", b"\xff\xfe")],
            [(f"{n}.txt", b"text") for n in range(11)],
        ]
        for files in cases:
            with self.subTest(names=[name for name, _ in files]):
                result = self.upload(files)
                self.assertIn(result.status_code, (400, 413, 422), result.text)
                self.assertIsInstance(result.json()["detail"], str)
                self.assertNotIn("secret", result.text)
                self.assertEqual(self.library(), original)

    @unittest.skipUnless(find_spec("pypdf"), "Install requirements/pdf.txt")
    def test_pdf_diagnostics_never_contain_uploaded_data(self):
        output = StringIO()
        with self.assertNoLogs("pypdf", level="WARNING"), redirect_stderr(output):
            result = self.upload([("private-name.pdf", b"SECRET malformed PDF")])
        self.assertEqual(result.status_code, 422)
        for secret in ("SECRET", "private-name"):
            self.assertNotIn(secret, result.text)
            self.assertNotIn(secret, output.getvalue())

    @unittest.skipUnless(find_spec("pypdf"), "Install requirements/pdf.txt")
    def test_pdf_upload_preserves_page_citations(self):
        from contextlib import chdir
        from tests.test_pdf_ingest import write_pdf
        with TemporaryDirectory() as directory, chdir(directory), patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
            path = Path(directory) / "guide.pdf"
            write_pdf(path, ["The library opens at noon.", None, "The office closes at five."])
            response = self.upload([("guide.pdf", path.read_bytes())])
            with TestClient(app) as restored:
                self.assertEqual(restored.get("/api/library").json()["documents"], response.json()["documents"])
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["documents"], [{"name": "guide.pdf", "chunks": 2, "skipped_pages": [2]}])
        data = self.ask(response.json()["revision"]).json()
        self.assertTrue(any("#P1-" in hit["source"] for hit in data["before"]))
        self.assertTrue(any("#P3-" in hit["source"] for hit in data["before"]))

    @unittest.skipUnless(find_spec("pypdf"), "Install requirements/pdf.txt")
    def test_scanned_pdf_in_mixed_upload_preserves_library(self):
        from tests.test_pdf_ingest import write_pdf
        original = self.library()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "scan.pdf"
            write_pdf(path, [None])
            result = self.upload([("valid.txt", b"The library opens at noon."),
                                  ("scan.pdf", path.read_bytes())])
        self.assertEqual(result.status_code, 422)
        self.assertEqual(self.library(), original)
        self.assertEqual(self.ask(original["revision"]).status_code, 200)

    def test_unicode_equivalent_filenames_are_rejected(self):
        original = self.library()
        result = self.upload([("café.txt", b"First"), ("cafe\u0301.txt", b"Second")])
        self.assertEqual(result.status_code, 422)
        self.assertEqual(result.json()["detail"], "Duplicate filenames are not allowed")
        self.assertEqual(self.library(), original)

    def test_body_limit_rejects_before_parsing(self):
        from policy_copilot.web_library import MAX_BODY_BYTES
        response = self.client.post("/api/library", content=b"x", headers={
            **EDITOR,
            "content-length": str(MAX_BODY_BYTES + 1), "content-type": "multipart/form-data"})
        self.assertEqual(response.status_code, 413)
        self.assertIsInstance(response.json()["detail"], str)

    def test_index_failure_rolls_back_and_releases_slot(self):
        original = self.library()
        with patch("policy_copilot.api.build_library", side_effect=RuntimeError("private document content")), \
             self.assertLogs("policy.api", level="ERROR") as logs:
            response = self.upload([("a.txt", b"private document content")])
        self.assertEqual(response.status_code, 500)
        self.assertIn("RuntimeError", logs.output[0])
        self.assertNotIn("private", str(logs.output))
        self.assertNotIn("private", response.text)
        self.assertEqual(self.library(), original)
        self.assertEqual(self.ask(original["revision"]).status_code, 200)

    def test_readers_can_ask_but_not_change_the_library(self):
        original = self.library()
        self.assertTrue(original["uploads"])
        for headers in ({}, {"Authorization": "Bearer wrong-key-1234567"}, {"Authorization": EDITOR_KEY},
                        {"Authorization": "Bearer "}, {"Authorization": "Bearer \u00e9".encode("latin-1")},
                        {"Authorization": f"Basic {EDITOR_KEY}"}):
            with self.subTest(headers=headers), patch("policy_copilot.api.build_library") as build:
                response = self.upload([("a.txt", b"A forged rule.")], headers)
                self.assertEqual(response.status_code, 403)
                self.assertNotIn(EDITOR_KEY, response.text)
                build.assert_not_called()
        # Some Starlette versions also route a path that ends in a line break.
        response = self.client.post("/api/library%0A", files=[("files", ("a.txt", b"A forged rule."))])
        self.assertIn(response.status_code, (403, 404))
        # A refusal comes before the size check, so readers cannot make the server read a body.
        self.assertEqual(self.client.post("/api/library", content=b"x", headers={
            "content-length": "999999999"}).status_code, 403)
        self.assertEqual(self.library(), original)
        self.assertEqual(self.ask(original["revision"]).status_code, 200)

    def test_uploads_are_off_without_an_editor_key(self):
        with patch.dict(os.environ, POLICY_EDITOR_KEY=""), TestClient(app, base_url="http://localhost") as client:
            self.assertFalse(client.get("/api/library").json()["uploads"])
            for headers in ({}, EDITOR, {"Authorization": "Bearer "}, {"Authorization": "Bearer None"}):
                response = client.post("/api/library", headers=headers, files=[("files", ("a.txt", b"x"))])
                self.assertEqual((response.status_code, response.json()["detail"]), (403, "Uploads are turned off"))
            response = client.post("/api/library%0A", files=[("files", ("a.txt", b"x"))])
            self.assertIn(response.status_code, (403, 404))

    def test_a_weak_editor_key_stops_the_start(self):
        for key in ("fifteen-letters", "has spaces in the key", "\u043a\u043b\u044e\u0447" * 5):
            with self.subTest(key=key), patch.dict(os.environ, POLICY_EDITOR_KEY=key), \
                    self.assertRaisesRegex(ValueError, "POLICY_EDITOR_KEY") as caught, TestClient(app):
                pass
            self.assertNotIn(key, str(caught.exception))

    def test_compose_starts_with_the_full_library_and_passes_the_key(self):
        from policy_copilot.model_answers import CORPUS
        root = Path(__file__).resolve().parents[1]
        name = CORPUS.relative_to(root).as_posix()
        self.assertEqual(name, "data/retrieval_v2/corpus.json")
        compose = (root / "compose.yaml").read_text(encoding="utf-8")
        self.assertIn("${POLICY_CORPUS:-" + name + "}", compose)
        self.assertIn("POLICY_EDITOR_KEY: ${POLICY_EDITOR_KEY:-}", compose)
        self.assertIn("!" + name, (root / ".dockerignore").read_text(encoding="utf-8").splitlines())

    def test_host_origin_and_browser_fetch_protection(self):
        for headers in ({"host": "attacker.example"}, {"origin": "https://evil.example"},
                        {"origin": "null"}, {"sec-fetch-site": "cross-site"},
                        {"origin": "http://localhost:9999"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.client.get("/api/library", headers=headers).status_code, 403)
                self.assertEqual(self.client.post("/api/ask", headers=headers, json={}).status_code, 403)
        self.assertEqual(self.client.get("/api/library", headers={
            "origin": "http://localhost", "sec-fetch-site": "same-origin"}).status_code, 200)
        self.assertEqual(self.client.get("/api/library", headers={"host": "[::1]:8000"}).status_code, 200)

    def test_bad_questions_and_context_errors_are_safe(self):
        revision = self.library()["revision"]
        for body in ({}, {"question": " ", "revision": revision},
                     {"question": "x" * 1001, "revision": revision},
                     {"question": "x", "revision": revision, "extra": "secret"}):
            result = self.client.post("/api/ask", json=body)
            self.assertEqual(result.status_code, 422)
            self.assertIsInstance(result.json()["detail"], str)
            self.assertNotIn("secret", result.text)
        from policy_copilot.model_answers import ContextLimitError
        with patch.object(PolicyQA, "answer", side_effect=ContextLimitError("private")):
            result = self.ask(revision)
        self.assertEqual(result.status_code, 422)
        self.assertNotIn("private", result.text)

    def test_personal_data_is_refused_before_inference(self):
        with patch.object(PolicyQA, "answer") as answer:
            result = self.ask(self.library()["revision"], "Can ana@example.com close her card?")
        self.assertEqual(result.status_code, 422)
        self.assertIn("an email address", result.json()["detail"])
        self.assertNotIn("ana@", result.text)
        answer.assert_not_called()

    def test_answer_failure_is_logged_without_the_question(self):
        revision = self.library()["revision"]
        with patch.object(PolicyQA, "answer", side_effect=RuntimeError("private")), \
             self.assertLogs("policy.api", level="ERROR") as logs:
            result = self.ask(revision)
        self.assertEqual(result.status_code, 500)
        self.assertIn("Unable to answer a question: RuntimeError", logs.output[0])
        self.assertNotIn("private", str(logs.output))

    def test_busy_ask_blocks_upload_and_second_ask(self):
        revision = self.library()["revision"]
        entered, release = Event(), Event()
        def slow_answer(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError
            return {"status": "abstained", "answer": "No", "citations": [],
                    "before": [], "after": []}
        with patch.object(PolicyQA, "answer", side_effect=slow_answer), ThreadPoolExecutor(1) as pool:
            first = pool.submit(self.ask, revision)
            try:
                self.assertTrue(entered.wait(5))
                response = self.ask(revision)
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["retry-after"], "5")
                self.assertEqual(self.upload([("a.txt", b"hello")]).status_code, 503)
                self.assertEqual(self.client.get("/health").status_code, 200)
            finally:
                release.set()
            self.assertEqual(first.result().status_code, 200)


if __name__ == "__main__":
    unittest.main()
