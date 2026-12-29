"""Reader ratings travel through the real Langfuse SDK to a local stand-in server."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from policy_copilot import tracing
from tests.test_tracing import langfuse_server
from tests.test_web import HAS_API, fake_qa

if HAS_API:
    from fastapi.testclient import TestClient
    from policy_copilot.api import app


@unittest.skipUnless(HAS_API, "Install requirements/api-test.txt")
class RatingTests(unittest.TestCase):
    def setUp(self):
        corpus = Path(self.enterContext(TemporaryDirectory())) / "corpus.json"
        corpus.write_text(json.dumps({"passages": [{"id": "sample#1", "text": "The library opens at noon."}]}))
        self.enterContext(patch.dict(os.environ, POLICY_CORPUS=str(corpus), POLICY_SAVE_LIBRARY="0"))
        self.enterContext(patch("policy_copilot.api.PolicyQA", side_effect=fake_qa))
        tracing.client.cache_clear()
        self.addCleanup(tracing.client.cache_clear)

    def client(self):
        return TestClient(app, base_url="http://localhost", raise_server_exceptions=False)

    def ask(self, client):
        revision = client.get("/api/library").json()["revision"]
        return client.post("/api/ask", json={"question": "When does the library open?", "revision": revision}).json()

    def test_a_rating_becomes_one_score_on_the_trace_of_the_answer(self):
        with langfuse_server() as received, self.client() as client:
            answer = self.ask(client)
            for body in ({"helpful": False}, {"helpful": False, "reason": "answer exists"}, {"helpful": True}):
                response = client.post("/api/ratings", json={"answer_id": answer["answer_id"], **body})
                self.assertEqual((response.status_code, response.content), (204, b""))
            tracing.client().flush()
            scores = [score for path, body in received if path.endswith("/scores") for score in json.loads(body)]
            traces = [body for path, body in received if "otel" in path]
        self.assertEqual({(s["traceId"], s["id"], s["name"], s["dataType"]) for s in scores},
                         {(answer["answer_id"], answer["answer_id"] + "-reader", "helpful to the reader", "BOOLEAN")})
        self.assertEqual([(s["value"], s["comment"]) for s in scores],
                         [(0, "no reason given"), (0, "answer exists"), (1, "no reason given")])
        # Langfuse replaces a score only within one day, and the newest one counts.
        times = [s["timestamp"] for s in scores]
        self.assertEqual((times, len({t[:10] for t in times})), (sorted(set(times)), 1))
        self.assertTrue(any(bytes.fromhex(answer["answer_id"]) in body for body in traces))

    def test_only_recent_answers_of_this_server_can_be_rated(self):
        with langfuse_server(), self.client() as client, patch("policy_copilot.api.MAX_RATED_ANSWERS", 2):
            ids = [self.ask(client)["answer_id"] for _ in range(3)]
            codes = [client.post("/api/ratings", json={"answer_id": key, "helpful": True}).status_code
                     for key in (*ids, "0" * 32)]
        self.assertEqual(codes, [404, 204, 204, 404])

    def test_free_text_and_unclear_ratings_are_refused(self):
        with langfuse_server(), self.client() as client, patch.object(tracing, "rate") as score:
            key = self.ask(client)["answer_id"]
            for body in ({"helpful": False, "reason": "Juan Cruz complained"}, {"helpful": False, "comment": "Juan"},
                         {"helpful": True, "reason": "incomplete"}, {"helpful": "no"}, {}):
                with self.subTest(body=body):
                    response = client.post("/api/ratings", json={"answer_id": key, **body})
                    self.assertEqual(response.status_code, 422)
                    self.assertNotIn("Juan", response.text)
        score.assert_not_called()

    def test_a_failed_save_is_reported(self):
        rejected = b'{"accepted": 0, "rejected": 1, "errors": [{"index": 0, "message": "private"}]}'
        for status, reply in ((401, b'{"message": "private"}'), (500, b"private"), (207, rejected)):
            with self.subTest(status=status), langfuse_server(status, reply), self.client() as client:
                key = self.ask(client)["answer_id"]
                with self.assertLogs("policy.api", "ERROR") as logs:
                    response = client.post("/api/ratings", json={"answer_id": key, "helpful": True})
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("private", response.text + "".join(logs.output))

    def test_a_rating_just_before_midnight_keeps_its_date(self):
        moment = datetime(2026, 12, 31, 23, 59, 59, 999500, timezone.utc)
        with langfuse_server(), self.client() as client, patch.object(tracing, "rate") as rate, \
                patch("policy_copilot.api.datetime") as clock:
            clock.now.return_value = moment
            key = self.ask(client)["answer_id"]
            for _ in range(2):
                client.post("/api/ratings", json={"answer_id": key, "helpful": True})
        self.assertEqual([call.args[3].date() for call in rate.call_args_list], [moment.date()] * 2)

    def test_answers_have_no_rating_without_langfuse(self):
        with patch.dict(os.environ, LANGFUSE_PUBLIC_KEY=""), self.client() as client:
            self.assertNotIn("answer_id", self.ask(client))
        with langfuse_server(), patch.dict(os.environ, LANGFUSE_TRACING_ENABLED="false"), self.client() as client:
            self.assertNotIn("answer_id", self.ask(client))


if __name__ == "__main__":
    unittest.main()
