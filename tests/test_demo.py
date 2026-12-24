from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from policy_copilot.demo import run_demo, verify_answer
from policy_copilot.model_answers import withheld


def cited(source, text):
    return {
        "status": "answered",
        "answer": f"{text} [{source}]",
        "citations": [{"source": source, "quote": text}],
        "reranked_top_five": [source],
    }


class DemoTests(unittest.TestCase):
    def test_checks_original_file_citation_and_both_card_actions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "card.txt"
            text = "The card can be locked in the mobile app. Unlocking restores purchases."
            path.write_text(text, encoding="utf-8")
            result = cited("card.txt#L1-C0", text)
            verify_answer(result, path)
            for change in (
                {"status": "abstained"},
                {"reranked_top_five": []},
                {"answer": "Unlocking restores purchases. [card.txt#L1-C0]"},
                {"answer": text + " [other.txt#L1-C0]"},
                {"citations": [{"source": "card.txt#L1-C0", "quote": "Edited."}]},
            ):
                with self.subTest(change=change), self.assertRaises(SystemExit):
                    verify_answer({**result, **change}, path)

    def test_demo_ingests_files_in_isolation_and_requires_a_refusal(self):
        with patch("policy_copilot.demo.PolicyQA") as factory, redirect_stdout(io.StringIO()):
            def answer(question, *, include_rankings):
                self.assertTrue(include_rankings)
                passages = factory.call_args.args[0]
                self.assertEqual(len(passages), 30)
                policy = next(p for p in passages if "Unlocking restores" in p["text"])
                return cited(policy["id"], policy["text"])

            qa = factory.return_value

            def respond(question, *, include_rankings):
                if "monthly fee" in question:
                    return withheld("model_reported_unknown")
                return answer(question, include_rankings=include_rankings)

            qa.answer.side_effect = respond
            run_demo()
            self.assertEqual(qa.answer.call_count, 2)
            self.assertFalse(factory.call_args.kwargs["cache_path"].parent.exists())
            qa.answer.side_effect = answer
            with self.assertRaisesRegex(SystemExit, "explicit refusal"):
                run_demo()
