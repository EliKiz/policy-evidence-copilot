from contextlib import contextmanager
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from evaluation.answers import evaluate_answers, send_scores
from policy_copilot import tracing
from policy_copilot.lexical import Hit
from policy_copilot.model_answers import SELECT, PolicyQA, ServerModel

SECRET_TEXT = "The branch opens at nine."


@contextmanager
def langfuse_server():
    """Collect what the real SDK sends over HTTP."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            received.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"successes": [], "errors": []}' if "otel" not in self.path else b"")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    env = {"LANGFUSE_BASE_URL": f"http://127.0.0.1:{server.server_port}", "LANGFUSE_SECRET_KEY": "sk-lf-test",
           "LANGFUSE_PUBLIC_KEY": f"pk-lf-{uuid4()}", "no_proxy": "127.0.0.1"}
    tracing.client.cache_clear()
    try:
        with patch.dict("os.environ", env):
            yield received
    finally:
        if tracing.client.cache_info().currsize:
            tracing.client().shutdown()
        tracing.client.cache_clear()
        server.shutdown()
        server.server_close()


def spans(received):
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    found = {}
    for path, body in received:
        if path.endswith("/otel/v1/traces"):
            for resource in ExportTraceServiceRequest.FromString(body).resource_spans:
                for scope in resource.scope_spans:
                    for span in scope.spans:
                        found.setdefault(span.name, []).append(span)
    return found


def fields(span):
    return {item.key: item.value.string_value for item in span.attributes}


def pipeline(outputs):
    qa = PolicyQA.__new__(PolicyQA)
    hit = Hit("hours.txt#L1-C0", SECRET_TEXT, 1.0)
    qa.search = SimpleNamespace(search=lambda question, k: [hit])
    qa.reranker = None
    qa.model = Mock()
    qa.model.complete.side_effect = outputs
    return qa


class TracingTests(unittest.TestCase):
    def setUp(self):
        tracing.client.cache_clear()
        self.addCleanup(tracing.client.cache_clear)
        rerank = patch("policy_copilot.model_answers.rerank_hits", lambda question, hits, reranker: hits)
        rerank.start()
        self.addCleanup(rerank.stop)

    def test_is_off_without_a_public_key(self):
        with patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": ""}):
            self.assertIsNone(tracing.client())
            self.assertEqual(pipeline(["[1]", "YES"]).answer("When?")["status"], "answered")

    def test_an_incomplete_setup_never_falls_back_to_the_cloud(self):
        for missing in ("LANGFUSE_BASE_URL", "LANGFUSE_SECRET_KEY"):
            env = {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_BASE_URL": "http://127.0.0.1:1", "LANGFUSE_SECRET_KEY": "sk"}
            with patch.dict("os.environ", {**env, missing: ""}), self.assertRaises(ValueError):
                tracing.client()

    def test_sends_the_steps_without_document_text(self):
        with langfuse_server() as received:
            pipeline(["[1]", "YES"]).answer("When does it open?")
            pipeline(["[]"]).answer("My name is Juan Cruz. When?")
            tracing.client().flush()
        found = spans(received)
        root = fields(found["answer"][0])
        self.assertEqual(root["langfuse.observation.input"], "When does it open?")
        self.assertIn("hours.txt#L1-C0", root["langfuse.observation.output"])
        self.assertEqual({found[name][0].parent_span_id for name in ("search", "rerank")},
                         {found["answer"][0].span_id})
        sent = b"".join(body for _, body in received)
        self.assertNotIn(SECRET_TEXT.encode(), sent)
        self.assertNotIn(b"Juan", sent)

    def test_an_error_is_raised_and_recorded_without_its_message(self):
        with langfuse_server() as received:
            with self.assertRaisesRegex(RuntimeError, "private"):
                with tracing.step("broken"):
                    raise RuntimeError("private")
            tracing.client().flush()
        self.assertEqual(fields(spans(received)["broken"][0])["langfuse.observation.status_message"], "RuntimeError")
        self.assertNotIn(b"private", b"".join(body for _, body in received))

    def test_model_calls_record_the_choice_and_hide_malformed_output(self):
        model = ServerModel.__new__(ServerModel)
        model.url, model.name = "http://model", "qwen"
        with langfuse_server() as received:
            for text in ("[1, 2]", SECRET_TEXT):
                reply = Mock()
                reply.__enter__ = lambda self: self
                reply.__exit__ = lambda self, *args: False
                content = {"choices": [{"message": {"content": text}}],
                           "usage": {"prompt_tokens": 70, "completion_tokens": 3}}
                with patch("policy_copilot.model_answers.urlopen", return_value=reply), \
                        patch("policy_copilot.model_answers.json.load", return_value=content):
                    self.assertEqual(model.complete(SELECT, {"question": "q"}, 9), text)
            tracing.client().flush()
        outputs = [fields(span)["langfuse.observation.output"] for span in spans(received)["select"]]
        self.assertEqual(outputs, ["[1, 2]", "malformed"])
        self.assertNotIn(SECRET_TEXT.encode(), b"".join(body for _, body in received))

    def test_an_evaluation_run_scores_every_question(self):
        labels = {"version": "v", "split": "development", "queries": [
            {"id": "a", "question": "When?", "relevant_ids": ["hours"]},
            {"id": "b", "question": "Fee?", "relevant_ids": []}]}
        with langfuse_server() as received:
            with tracing.session("development run"):
                report = evaluate_answers(labels, pipeline(["[1]", "YES", "[1]", "YES"]), {"hours.txt#L1-C0": "hours"})
            with patch("evaluation.answers.audit", return_value={
                    "queries": [{"id": "a", "missing": [], "exact_sources": True}]}), \
                    patch.object(tracing.client(), "create_score") as create:
                send_scores(report)
            tracing.client().flush()
        scores = {(call.kwargs["name"], call.kwargs["value"]) for call in create.call_args_list}
        self.assertEqual(scores, {("complete answer", 1), ("correct refusal", 0)})
        roots = spans(received)["evaluation"]
        self.assertEqual({span.trace_id.hex() for span in roots}, {row["trace_id"] for row in report["queries"]})
        self.assertEqual({fields(span)["session.id"] for span in roots}, {"development run"})


if __name__ == "__main__":
    unittest.main()
