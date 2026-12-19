import unittest

from benchmark_qwen import REVISIONS
from benchmark_retrieval import load_dataset
from compare_qwen_reports import compare


def report(size):
    rows = [{**case, "split": split, "seconds": 1, "status": "abstained",
             "citations": [], "exact_sources": False}
            for split in ("development", "held-out")
            for case in load_dataset(split=split)[1]["queries"]]
    return {"size": size, "revision": REVISIONS[size], "quantization": "Q4_K_M",
            "input_sha256": "a" * 64, "queries": rows}


class PairedReports(unittest.TestCase):
    def setUp(self):
        self.small, self.large = report("1.5B"), report("7B")

    def test_matches_by_id_and_excludes_negative_cases_from_gains(self):
        for data, index in ((self.small, 0), (self.large, 1)):
            row = data["queries"][index]
            row.update(status="answered", exact_sources=True,
                       citations=[{"source": source} for source in row["relevant_ids"]])
        self.large["queries"].reverse()
        dev, held = compare(self.small, self.large)
        self.assertEqual(dev["outcomes"]["q01"], ["exact", "abstained"])
        self.assertEqual((dev["only_1.5B"], dev["only_7B"], dev["neither"]), (1, 1, 14))
        self.assertEqual(held["neither"], 16)
        self.assertEqual(held["7B"]["refused"], 4)

    def test_rejects_mixed_or_incomplete_runs(self):
        for change in ("digest", "duplicate", "missing", "question", "score", "model"):
            other = report("7B")
            rows = other["queries"]
            if change == "digest":
                other["input_sha256"] = "b" * 64
            elif change == "duplicate":
                rows.append(rows[0])
            elif change == "missing":
                rows.pop()
            elif change == "question":
                rows[0]["question"] = "Changed?"
            elif change == "score":
                rows[0]["exact_sources"] = True
            else:
                other["revision"] = "other"
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(compare(self.small, other))
