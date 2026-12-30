"""Offline tests for the Redis-backed indexing lifecycle."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import chdir
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
import time
import unittest
from unittest.mock import MagicMock, call, patch

from policy_copilot.indexing import (
    IndexJobs, QUEUE, WRITE, index_files, key, pack_files, process_job, unpack_files,
    validate_result, worker,
)
from tests.test_web import Encoder, fake_qa

HAS_API = all(find_spec(name) for name in ("fastapi", "httpx", "multipart"))


class FakeRedis:
    """Small in-memory implementation of the Redis operations used by the API."""
    def __init__(self):
        self.data = {}
        self.queue = []
        self.lock = Lock()

    def pipeline(self, transaction=True):
        return self

    def set(self, key, value, **kwargs):
        with self.lock:
            self.data[key] = value.encode() if isinstance(value, str) else value
        return self

    def get(self, key):
        with self.lock:
            return self.data.get(key)

    def delete(self, *keys):
        with self.lock:
            for key in keys:
                self.data.pop(key, None)
        return self

    def rpush(self, key, value):
        assert key == QUEUE
        with self.lock:
            self.queue.append(value)
        return self

    def lrem(self, key, count, value):
        with self.lock:
            self.queue = [item for item in self.queue if item != value]
        return self

    def expire(self, key, ttl):
        return self

    def execute(self):
        return []

    def eval(self, script, numkeys, lease, status_key, result_key, status, result, ttl):
        assert script == WRITE and numkeys == 3
        job = lease.removesuffix(":lease")
        assert lease == job + ":lease"
        assert status_key == job + ":status" and result_key == job + ":result"
        assert isinstance(ttl, int) and ttl > 0
        with self.lock:
            if lease not in self.data:
                return 0
            self.data[status_key] = status.encode()
            if result:
                self.data[result_key] = result
            return 1

    def close(self):
        pass


def wait_for(check, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for job")


class IndexValidationTests(unittest.TestCase):
    def test_round_trip_and_result_validation(self):
        files = [("guide.md", b"The library opens at noon.")]
        self.assertEqual(unpack_files(pack_files(files)), files)
        encoder = Encoder()
        data = index_files(files, encoder)
        passages, vectors = validate_result(json.dumps(data).encode(), ["guide.md"], encoder)
        self.assertEqual(passages[0]["id"], "guide.md#L1-C0")
        self.assertEqual(len(vectors), 1)
        for change in ("model", "vector", "nan", "source", "nul", "duplicate"):
            broken = json.loads(json.dumps(data))
            if change == "model":
                broken["model"]["id"] = "other"
            elif change == "vector":
                broken["vectors"] = [[1]]
            elif change == "nan":
                broken["vectors"] = [[float("nan"), 1]]
            elif change == "source":
                broken["passages"][0]["id"] = "../other#L1-C0"
            elif change == "nul":
                broken["passages"][0]["text"] += "\x00"
            else:
                broken["passages"].append(broken["passages"][0])
                broken["vectors"].append(broken["vectors"][0])
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                validate_result(json.dumps(broken).encode(), ["guide.md"], encoder)

    def test_expiry_during_snapshot_serialization_keeps_both_previous_versions(self):
        for stop in (False, True):
            with self.subTest(stop=stop), TemporaryDirectory() as directory, chdir(directory), \
                    patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
                store = FakeRedis()
                jobs = IndexJobs(store, timeout=1)
                job = jobs.pending = "job"
                previous = fake_qa([{"id": "old", "text": "Previous library."}])
                library = {"current": previous}
                path = Path(".rag-cache/workspace-v1.json")
                path.parent.mkdir()
                path.write_text("old snapshot")
                raw = index_files([("new.txt", b"Replacement text.")], Encoder())
                store.set(key(job, "status"), "finished")
                store.set(key(job, "result"), json.dumps(raw))
                now = [0]
                dump = json.dump

                def slow_dump(*args, **kwargs):
                    dump(*args, **kwargs)
                    if stop:
                        jobs.stop.set()
                    else:
                        now[0] = 1  # Exactly at the deadline, before replace.

                with patch("policy_copilot.indexing.time.monotonic", side_effect=lambda: now[0]), \
                        patch("policy_copilot.web_library.json.dump", side_effect=slow_dump):
                    jobs.monitor(job, ["new.txt"], library, previous)
                self.assertEqual(jobs.get(job)["status"], "failed")
                self.assertIs(library["current"], previous)
                self.assertEqual(path.read_text(), "old snapshot")
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_shutdown_prevents_late_publication(self):
        redis = FakeRedis()
        jobs = IndexJobs(redis, timeout=5)
        qa = fake_qa([{"id": "old#1", "text": "Old"}])
        library = {"current": "original"}
        job = jobs.submit([("guide.md", b"New")], library, qa)
        jobs.close()
        redis.set(key(job, "status"), "finished")
        time.sleep(0.25)
        self.assertEqual(library["current"], "original")
        self.assertEqual(jobs.get(job)["status"], "failed")
        self.assertIsNone(redis.get(key(job, "lease")))


class WorkerTests(unittest.TestCase):
    job = "a" * 32
    url = "redis://test"

    def setUp(self):
        self.redis = FakeRedis()
        self.client = self.enterContext(patch("policy_copilot.indexing.redis_client", return_value=self.redis))
        self.encoder = self.enterContext(patch("policy_copilot.indexing.MiniLMEncoder", side_effect=Encoder))

    def seed(self, payload=None, lease=True):
        if lease:
            self.redis.set(key(self.job, "lease"), "1")
        if payload is not None:
            self.redis.set(key(self.job, "payload"), payload)

    def test_success_writes_validated_result(self):
        files = [("guide.md", b"The library opens at noon.")]
        self.seed(pack_files(files))
        process_job(self.url, self.job, 45)
        self.client.assert_called_once_with(self.url)
        self.encoder.assert_called_once_with()
        self.assertEqual(self.redis.get(key(self.job, "status")), b"finished")
        passages, vectors = validate_result(self.redis.get(key(self.job, "result")),
                                            ["guide.md"], Encoder())
        self.assertEqual(passages[0]["text"], "The library opens at noon.")
        self.assertEqual(len(vectors), 1)

    def test_missing_payload_or_lease_never_loads_encoder(self):
        self.seed()
        process_job(self.url, self.job, 45)
        self.assertIsNone(self.redis.get(key(self.job, "status")))
        self.redis.delete(key(self.job, "lease"))
        self.seed(pack_files([("guide.md", b"private")]), lease=False)
        process_job(self.url, self.job, 45)
        self.assertIsNone(self.redis.get(key(self.job, "status")))
        self.assertIsNone(self.redis.get(key(self.job, "result")))
        self.encoder.assert_not_called()

    def test_invalid_payload_reports_failure_without_content(self):
        self.seed(b"private invalid JSON")
        with self.assertLogs("policy.indexing", level="ERROR") as logs:
            process_job(self.url, self.job, 45)
        self.assertIn(self.job, logs.output[0])
        self.assertIn("JSONDecodeError", logs.output[0])
        self.assertNotIn("private", str(logs.output))
        self.assertEqual(self.redis.get(key(self.job, "status")), b"failed")
        self.assertIsNone(self.redis.get(key(self.job, "result")))
        self.encoder.assert_not_called()

    def test_worker_terminates_and_kills_timed_out_child(self):
        self.seed()
        self.redis.blpop = MagicMock(side_effect=[(QUEUE.encode(), self.job.encode()), KeyboardInterrupt()])
        self.redis.exists = lambda name: self.redis.get(name) is not None
        child = MagicMock()
        child.is_alive.side_effect = [True, True]
        with patch.dict(os.environ, POLICY_REDIS_URL=self.url, POLICY_INDEX_TIMEOUT_SECONDS="5"), \
             patch("policy_copilot.indexing.multiprocessing.get_context") as context:
            context.return_value.Process.return_value = child
            with self.assertRaises(KeyboardInterrupt):
                worker()
        context.assert_called_once_with("spawn")
        context.return_value.Process.assert_called_once_with(target=process_job, args=(self.url, self.job, 35))
        child.start.assert_called_once_with()
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual(child.join.call_args_list, [call(5), call(2), call()])
        self.assertEqual(self.redis.get(key(self.job, "status")), b"failed")

    def test_worker_logs_an_outage_once(self):
        self.redis.blpop = MagicMock(side_effect=[
            ConnectionError("private"), ConnectionError("private"), None,
            ConnectionError("private"), KeyboardInterrupt()])
        with patch.dict(os.environ, POLICY_REDIS_URL=self.url), patch("policy_copilot.indexing.time.sleep"), \
             self.assertLogs("policy.indexing", level="ERROR") as logs:
            with self.assertRaises(KeyboardInterrupt):
                worker()
        self.assertEqual(len(logs.output), 2)
        self.assertNotIn("private", str(logs.output))

    def test_worker_reports_nonzero_child_exit(self):
        self.seed()
        self.redis.blpop = MagicMock(side_effect=[(QUEUE.encode(), self.job.encode()), KeyboardInterrupt()])
        self.redis.exists = lambda name: self.redis.get(name) is not None
        child = MagicMock()
        child.is_alive.return_value = False
        child.exitcode = 3
        with patch.dict(os.environ, POLICY_REDIS_URL=self.url, POLICY_INDEX_TIMEOUT_SECONDS="5"), \
             patch("policy_copilot.indexing.multiprocessing.get_context") as context:
            context.return_value.Process.return_value = child
            with self.assertRaises(KeyboardInterrupt):
                worker()
        child.terminate.assert_not_called()
        self.assertEqual(self.redis.get(key(self.job, "status")), b"failed")


@unittest.skipUnless(HAS_API, "Install requirements/api-test.txt")
class AsyncIndexTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from policy_copilot.api import app

        self.root = Path(self.enterContext(TemporaryDirectory()))
        corpus = self.root / "corpus.json"
        corpus.write_text(json.dumps({"passages": [{"id": "old#1", "text": "Old library."}]}))
        self.redis = FakeRedis()
        self.enterContext(patch.dict(os.environ, POLICY_CORPUS=str(corpus),
                                     POLICY_REDIS_URL="redis://test", POLICY_SAVE_LIBRARY="0",
                                     POLICY_EDITOR_KEY="test-editor-key-1234",
                                     POLICY_INDEX_TIMEOUT_SECONDS="2"))
        self.enterContext(patch("policy_copilot.api.redis_client", return_value=self.redis))
        self.enterContext(patch("policy_copilot.api.PolicyQA", side_effect=fake_qa))
        self.client = self.enterContext(TestClient(app, base_url="http://localhost",
                                                   raise_server_exceptions=False))
        self.editor = {"Authorization": "Bearer test-editor-key-1234"}

    def upload(self, data=b"The library opens at noon."):
        return self.client.post("/api/library", headers=self.editor,
                                files=[("files", ("guide.md", data))])

    def job(self, job):
        return self.client.get("/api/jobs/" + job).json()

    def finish(self, job, data=None):
        result = index_files([("guide.md", data or b"The library opens at noon.")], Encoder())
        self.redis.set(key(job, "result"), json.dumps(result))
        self.redis.set(key(job, "status"), "finished")

    def test_queue_publish_and_ask_old_library_without_inference_lock(self):
        initial = self.client.get("/api/library").json()
        result = self.upload()
        self.assertEqual(result.status_code, 202, result.text)
        job = result.json()["job_id"]
        self.assertEqual(result.json()["status"], "queued")
        self.assertEqual(self.client.get("/api/library").json()["job_id"], job)
        self.assertEqual(self.upload().status_code, 409)
        self.redis.set(key(job, "status"), "indexing")
        wait_for(lambda: self.job(job)["status"] == "indexing")
        answer = self.client.post("/api/ask", json={"question": "library?", "revision": initial["revision"]})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.finish(job)
        wait_for(lambda: self.job(job)["status"] == "ready")
        current = self.client.get("/api/library").json()
        self.assertNotIn("job_id", current)
        self.assertEqual(current, {**self.job(job)["library"], "uploads": True, "role_access": False})
        self.assertNotEqual(current["revision"], initial["revision"])
        self.assertEqual(self.client.post("/api/ask", json={
            "question": "library?", "revision": initial["revision"]}).status_code, 409)
        wait_for(lambda: self.redis.get(key(job, "payload")) is None)

    def test_replacement_during_answer_rejects_the_old_response_and_rating(self):
        initial = self.client.get("/api/library").json()
        job = self.upload().json()["job_id"]
        started, resume = Event(), Event()

        def slow_answer(*args, **kwargs):
            started.set()
            self.assertTrue(resume.wait(5))
            return {"answer": "Old", "answer_id": "obsolete", "status": "answered",
                    "citations": [], "before": [], "after": []}

        with patch("policy_copilot.model_answers.PolicyQA.answer", side_effect=slow_answer), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.client.post, "/api/ask", json={
                "question": "When?", "revision": initial["revision"]})
            try:
                self.assertTrue(started.wait(2))
                self.finish(job)
                wait_for(lambda: self.job(job)["status"] == "ready")
            finally:
                resume.set()
            self.assertEqual(pending.result().status_code, 409)
        rating = self.client.post("/api/ratings", json={"answer_id": "obsolete", "helpful": True})
        self.assertEqual(rating.status_code, 404)
        latest = self.client.get("/api/library").json()
        self.assertEqual(self.client.post("/api/ask", json={
            "question": "When?", "revision": latest["revision"]}).status_code, 200)

    def test_failure_timeout_and_invalid_result_preserve_library(self):
        initial = self.client.get("/api/library").json()
        for failure in ("failed", "invalid", "timeout"):
            with self.subTest(failure=failure):
                job = self.upload().json()["job_id"]
                if failure == "failed":
                    self.redis.set(key(job, "status"), "failed")
                elif failure == "invalid":
                    self.redis.set(key(job, "result"), b'{"secret":"private"}')
                    self.redis.set(key(job, "status"), "finished")
                wait_for(lambda: self.job(job)["status"] == "failed")
                self.assertNotIn("private", str(self.job(job)))
                self.assertEqual(self.client.get("/api/library").json(), initial)
                self.assertIsNone(self.redis.get(key(job, "lease")))

    def test_incomplete_worker_result_cannot_replace_or_persist_the_library(self):
        initial = self.client.get("/api/library").json()
        files = [("files", ("guide.md", b"Guide.")), ("files", ("More info.txt", b"Extra."))]
        with patch("policy_copilot.indexing.persist_library") as persist:
            job = self.client.post("/api/library", headers=self.editor, files=files).json()["job_id"]
            self.finish(job, b"Guide.")  # The worker omitted the second file.
            wait_for(lambda: self.job(job)["status"] == "failed")
            persist.assert_not_called()
        self.assertEqual(self.client.get("/api/library").json(), initial)
        self.assertIsNone(self.redis.get(key(job, "lease")))

    @unittest.skipUnless(find_spec("pypdf"), "Install requirements/pdf.txt")
    def test_queued_mixed_pdf_lists_skipped_pages_for_that_file_only(self):
        from tests.test_pdf_ingest import write_pdf

        path = self.root / "guide.pdf"
        write_pdf(path, [None, "Open daily.", None])
        files = [("rules.txt", b"First rule."), ("Guide 1.pdf", path.read_bytes())]
        job = self.client.post("/api/library", headers=self.editor,
                               files=[("files", pair) for pair in files]).json()["job_id"]
        self.redis.set(key(job, "result"), json.dumps(index_files(files, Encoder())))
        self.redis.set(key(job, "status"), "finished")
        wait_for(lambda: self.job(job)["status"] == "ready")
        self.assertEqual(self.client.get("/api/library").json()["documents"], [
            {"name": "rules.txt", "chunks": 1},
            {"name": "Guide 1.pdf", "chunks": 1, "skipped_pages": [1, 3]},
        ])

    def test_on_time_worker_commits_a_matching_snapshot(self):
        with chdir(self.root), patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
            job = self.upload().json()["job_id"]
            self.finish(job)
            wait_for(lambda: self.job(job)["status"] == "ready")
            saved = json.loads(Path(".rag-cache/workspace-v1.json").read_text())
            self.assertEqual(saved["passages"][0]["id"], "guide.md#L1-C0")
            self.assertEqual(self.client.get("/api/library").json()["documents"],
                             [{"name": "guide.md", "chunks": 1}])

    def test_snapshot_failure_preserves_library_and_snapshot(self):
        initial = self.client.get("/api/library").json()
        with chdir(self.root), patch.dict(os.environ, POLICY_SAVE_LIBRARY="1"):
            with patch("policy_copilot.indexing.persist_library", side_effect=OSError("private")):
                job = self.upload().json()["job_id"]
                self.finish(job)
                wait_for(lambda: self.job(job)["status"] == "failed")
        self.assertEqual(self.client.get("/api/library").json(), initial)
        self.assertFalse((self.root / ".rag-cache/workspace-v1.json").exists())

    def test_overlapping_submissions_only_one_accepted(self):
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: self.upload().status_code, range(4)))
        self.assertEqual(sorted(results), [202, 409, 409, 409])

    def test_a_reader_cannot_block_or_queue_an_upload(self):
        with patch("policy_copilot.api.LocalBoundary.bounded_upload", side_effect=AssertionError):
            self.assertEqual(self.client.post("/api/library", files=[("files", ("a.txt", b"x"))]).status_code, 403)
        self.assertEqual(self.redis.queue, [])
        self.assertEqual(self.upload().status_code, 202)

    def test_invalid_upload_does_not_enqueue(self):
        result = self.client.post("/api/library", headers=self.editor, files=[("files", ("../bad.txt", b"x"))])
        self.assertEqual(result.status_code, 422)
        self.assertEqual(self.redis.queue, [])
        self.assertEqual(self.client.get("/api/jobs/unknown").status_code, 404)


if __name__ == "__main__":
    unittest.main()
