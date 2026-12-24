from collections import Counter
import json
import unittest

from benchmark_retrieval import DATASETS, evaluate
from build_public_benchmark import SELECTION, build


def document(doc_id, text, spans):
    return {"doc_id": doc_id, "domain": "test", "doc_text": text, "spans": {
        key: {"text_sp": value, "start_sp": text.index(value), "end_sp": text.index(value) + len(value)}
        for key, value in spans.items()}}


class BuildTests(unittest.TestCase):
    answer = "A replacement permit arrives within ten business days of the request."

    def setUp(self):
        self.documents = {
            "Permits#1_0": document("Permits#1_0", f"Permits\n\n{self.answer}", {"1": self.answer}),
            "Copies#1_0": document("Copies#1_0", f"Summary\n\n{self.answer} Fees apply.", {}),
            "Hidden#1_0": document("Hidden#1_0", "The hidden page.", {"1": "The hidden page."}),
        }
        self.dialogues = {key: {"doc_id": doc, "turns": [
            {"turn_id": 1, "utterance": "How\nlong does it take?", "references": []},
            {"turn_id": 2, "utterance": "Reply", "references": [{"sp_id": "1"}]},
        ]} for key, doc in (("a", "Permits#1_0"), ("b", "Hidden#1_0"))}
        self.selection = {"excluded_pages": ["Hidden"], "questions": [
            {"split": "development", "answerable": True, "dialogue": "a", "turn": 1},
            {"split": "held-out", "answerable": False, "dialogue": "b", "turn": 1},
        ]}

    def test_labels_include_copies_and_exclude_hidden_pages(self):
        corpus, labels = build(self.documents, self.dialogues, self.selection)
        texts = {passage["id"]: passage["text"] for passage in corpus["passages"]}
        self.assertNotIn("hidden", " ".join(texts.values()))
        query = labels["development"]["queries"][0]
        self.assertEqual(query["question"], "How long does it take?")
        self.assertEqual({key.split("#")[0] for key in query["relevant_ids"]},
                         {"test/permits-1-0", "test/copies-1-0"})
        self.assertTrue(all(self.answer in texts[key] for key in query["relevant_ids"]))
        self.assertEqual(labels["held-out"]["queries"][0]["relevant_ids"], [])

    def test_rejects_an_unanswerable_question_with_a_visible_page(self):
        self.selection["excluded_pages"] = []
        with self.assertRaisesRegex(ValueError, "contradicts"):
            build(self.documents, self.dialogues, self.selection)


class SelectionTests(unittest.TestCase):
    def test_splits_do_not_share_questions(self):
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        keys = [(q["dialogue"], q["turn"]) for q in selection["questions"]]
        self.assertEqual(len(keys), len(set(keys)))
        counts = Counter((q["split"], q["answerable"]) for q in selection["questions"])
        self.assertEqual(counts, {("development", True): 80, ("development", False): 24,
                                  ("held-out", True): 79, ("held-out", False): 16})
        self.assertEqual(len(set(selection["excluded_pages"])), 22)


@unittest.skipUnless(DATASETS["doc2dial"].is_dir(), "Build the Doc2Dial dataset first")
class BuiltDatasetTests(unittest.TestCase):
    def test_documented_lexical_snapshot(self):
        questions = []
        for split, hit, mrr in (("development", 60 / 80, 0.6229), ("held-out", 56 / 79, 0.5616)):
            with self.subTest(split=split):
                report = evaluate(DATASETS["doc2dial"], split=split)
                self.assertEqual(report["passage_count"], 5113)
                self.assertAlmostEqual(report["ranking"]["hit_at_5"], hit)
                self.assertAlmostEqual(report["ranking"]["mrr_at_5"], mrr, places=4)
                low, high = report["hit_at_5_ci95"]
                self.assertTrue(low < hit < high)
                questions.append({row["question"].casefold() for row in report["queries"]})
        self.assertTrue(questions[0].isdisjoint(questions[1]))


if __name__ == "__main__":
    unittest.main()
