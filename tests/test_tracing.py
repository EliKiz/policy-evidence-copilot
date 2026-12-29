from contextlib import contextmanager, redirect_stdout
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from evaluation.answers import main
from evaluation.coverage import LABELS, audit
from evaluation.retrieval import load_dataset, original_ids
from policy_copilot import tracing
from policy_copilot.lexical import Hit
from policy_copilot.model_answers import SELECT, PolicyQA, ServerModel

SECRET_TEXT = "The branch opens at nine."


@contextmanager
def langfuse_server(score_status=202, score_reply=b'{"accepted": 1}'):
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
            scores = self.path.endswith("/scores")
            self.send_response(score_status if scores else 200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if scores:
                self.wfile.write(score_reply)
                return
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
    qa.search = SimpleNamespace(search=lambda question, k, role: [hit])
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
            for text in ("[1, 2]", SECRET_TEXT, "[4111 1111 1111 1111]"):
                reply = Mock()
                reply.__enter__ = lambda self: self
                reply.__exit__ = lambda self, *args: False
                content = {"choices": [{"message": {"content": text}}],
                           "usage": {"prompt_tokens": 70, "completion_tokens": 3}}
                with patch("policy_copilot.model_answers.urlopen", return_value=reply), \
                        patch("policy_copilot.model_answers.json.load", return_value=content):
                    self.assertEqual(model.complete(SELECT, {"question": "q", "sentences": SECRET_TEXT}, 9), text)
            tracing.client().flush()
        outputs = [fields(span)["langfuse.observation.output"] for span in spans(received)["select"]]
        self.assertEqual(outputs, ["[1, 2]", "malformed", "malformed"])
        self.assertEqual(json.loads(fields(spans(received)["select"][0])["langfuse.observation.usage_details"]),
                         {"input": 70, "output": 3})
        self.assertNotIn(SECRET_TEXT.encode(), b"".join(body for _, body in received))

    def test_a_failing_langfuse_package_does_not_cost_an_answer(self):
        with langfuse_server():
            observation = Mock(trace_id="t")
            observation.update.side_effect = RuntimeError
            started = Mock(__enter__=lambda self: observation, __exit__=Mock(side_effect=RuntimeError))
            for start in (Mock(side_effect=RuntimeError), Mock(return_value=started)):
                with patch.object(tracing.client(), "start_as_current_observation", start), \
                        self.assertLogs("policy.tracing", "WARNING"):
                    self.assertEqual(pipeline(["[1]", "YES"]).answer("When?")["status"], "answered")
                    with self.assertRaises(KeyError), tracing.step("broken"):
                        raise KeyError

    def test_other_instrumentation_stays_separate(self):
        from opentelemetry.sdk.trace import TracerProvider

        shared = TracerProvider()
        with patch("opentelemetry.trace.get_tracer_provider", return_value=shared), \
                patch.object(shared, "add_span_processor") as add, langfuse_server():
            self.assertIsNotNone(tracing.client())
        add.assert_not_called()

    def test_an_incomplete_setup_stops_the_start(self):
        names = ("DenseRetriever", "MiniLMEncoder", "MiniLMReranker", "ServerModel")
        with patch.multiple("policy_copilot.model_answers", **{name: Mock() for name in names}), \
                patch.dict("os.environ", {"LANGFUSE_PUBLIC_KEY": "pk", "LANGFUSE_BASE_URL": ""}), \
                self.assertRaises(ValueError):
            PolicyQA([])

    def test_scores_of_a_run_equal_the_quality_gate(self):
        corpus, labels = load_dataset(split="development")
        required = json.loads(LABELS.read_text(encoding="utf-8"))
        source_of = {original: source for source, original in original_ids(corpus).items()}
        texts = {passage["id"]: passage["text"] for passage in corpus["passages"]}
        answers = {}
        for number, case in enumerate(labels["queries"]):
            chosen = [(source_of[key], sentence) for key, items in required.get(case["id"], {}).items()
                      for sentence in items]
            extra = next(key for key in texts if original_ids(corpus)[key] not in case["relevant_ids"])
            # Complete, an extra source, a missing sentence, then a rejected answer.
            kind = number % 4
            if kind == 1 or not chosen:
                chosen = chosen + [(extra, texts[extra].split(". ")[0].rstrip(".") + ".")]
            elif kind == 2:
                chosen = chosen[1:]
            if kind == 3 or not chosen or any(text not in texts[source] for source, text in chosen):
                answers[case["question"]] = {"status": "rejected", "answer": "", "citations": []}
            else:
                answers[case["question"]] = {
                    "status": "answered", "answer": "\n".join(f"{text} [{source}]" for source, text in chosen),
                    "citations": [{"source": key, "quote": texts[key]} for key in dict(chosen)]}

        class FakeQA:
            def __init__(self, passages, model=None):
                pass

            def answer(self, question, **options):
                return dict(answers[question])

        with langfuse_server() as received, TemporaryDirectory() as directory, \
                patch("evaluation.answers.PolicyQA", FakeQA), redirect_stdout(io.StringIO()):
            path = Path(directory) / "report.json"
            with patch.object(tracing.client(), "create_score") as create:
                main(["--output", str(path)])
            tracing.client().flush()
            report = json.loads(path.read_text(encoding="utf-8"))
        calls = [call.kwargs for call in create.call_args_list]
        self.assertEqual({call["data_type"] for call in calls}, {"BOOLEAN"})
        self.assertEqual([call["trace_id"] for call in calls], [row["trace_id"] for row in report["queries"]])
        complete = [call["value"] for call in calls if call["name"] == "complete answer"]
        refused = [call["value"] for call in calls if call["name"] == "correct refusal"]
        expected = audit(report)
        self.assertTrue(0 < expected["complete_with_exact_sources"] < expected["complete"] < len(complete))
        self.assertTrue(0 < report["false_answers"] < len(refused))
        self.assertEqual((len(complete), sum(complete)),
                         (expected["answerable"], expected["complete_with_exact_sources"]))
        self.assertEqual(refused.count(0), report["false_answers"])
        roots = spans(received)["evaluation"]
        self.assertEqual(len(roots), len(calls))
        self.assertEqual({fields(span)["langfuse.observation.input"] for span in roots},
                         {case["id"] for case in labels["queries"]})
        session, = {fields(span)["session.id"] for span in roots}
        self.assertTrue(session.startswith("development "))


if __name__ == "__main__":
    unittest.main()
