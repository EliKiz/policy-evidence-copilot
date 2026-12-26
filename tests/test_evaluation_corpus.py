import json
from pathlib import Path
import unittest

DATA = Path(__file__).resolve().parents[1] / "data"


def passages(version):
    return json.loads((DATA / version / "corpus.json").read_text(encoding="utf-8"))["passages"]


class EvaluationCorpusTests(unittest.TestCase):
    def test_extends_the_demo_corpus_and_marks_every_verbatim_copy(self):
        demo, full = passages("retrieval_v1"), passages("retrieval_v2")
        self.assertEqual(full[:len(demo)], demo)
        self.assertEqual(len({p["id"] for p in full}), len(full))
        originals = {p["id"]: p["text"] for p in full if "duplicate_of" not in p}
        self.assertEqual(len(set(originals.values())), len(originals))
        for copy in (p for p in full if "duplicate_of" in p):
            self.assertEqual(copy["text"], originals[copy["duplicate_of"]])

    def test_every_outdated_rule_has_an_end_date_and_no_question_needs_one(self):
        full = passages("retrieval_v2")
        outdated = {p["id"] for p in full if p["text"].startswith(("Archived rule", "Superseded in"))}
        self.assertEqual({p["id"] for p in full if "valid_to" in p}, outdated)
        self.assertEqual(len(outdated), 26)
        for name in ("queries.json", "held_out.json"):
            queries = json.loads((DATA / "retrieval_v2" / name).read_text(encoding="utf-8"))["queries"]
            self.assertFalse(outdated & {key for query in queries for key in query["relevant_ids"]})


if __name__ == "__main__":
    unittest.main()
