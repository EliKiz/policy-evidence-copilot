from copy import deepcopy
import unittest
from unittest.mock import Mock

from benchmark_retrieval import load_dataset
from replay_refusals import replay
from tests.test_sentence_coverage import fixture


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.docs = load_dataset(split="development")[0]["passages"]
        self.report = fixture()
        self.report["model"] = {"id": "stub"}
        for row in self.report["queries"]:
            if not row["relevant_ids"]:
                row["status"] = "unverified"

    def refuse(self, index, first, second):
        row = self.report["queries"][index]
        row.update(status="rejected", answer="Unknown", citations=[],
                   dense_top_five=[first], reranked_top_five=[second])

    def test_separate_single_hit_trials_and_no_report_changes(self):
        first = self.report["queries"][3]["relevant_ids"][0]
        second = self.report["queries"][4]["relevant_ids"][0]
        self.refuse(3, first, second)
        before = deepcopy(self.report)
        model = Mock()
        model.complete.side_effect = ["[1,2]", "YES", "[1]", "YES"]
        result = replay(self.report, self.docs, model)
        self.assertEqual(result["counts"]["dense"], {"complete": 1})
        self.assertEqual(result["counts"]["reranked"], {"source_mismatch": 1})
        self.assertEqual(len(model.complete.call_args_list[0].args[1]["sentences"]), 2)
        self.assertEqual(len(model.complete.call_args_list[2].args[1]["sentences"]), 1)
        self.assertEqual(self.report, before)

    def test_shared_leader_runs_once_and_records_partial_and_false_answers(self):
        source = self.report["queries"][3]["relevant_ids"][0]
        self.refuse(3, source, source)
        self.refuse(16, source, source)
        model = Mock()
        model.complete.side_effect = ["[1]", "YES", "[1]", "YES"]
        result = replay(self.report, self.docs, model)
        self.assertEqual(model.complete.call_count, 4)
        self.assertEqual(result["answerable_refusals"], 1)
        self.assertEqual(result["unanswerable_refusals"], 1)
        for counter in result["counts"].values():
            self.assertEqual(counter, {"incomplete": 1, "false_answer": 1})

    def test_unreadable_retry_is_never_a_recovery(self):
        source = self.report["queries"][3]["relevant_ids"][0]
        self.refuse(3, source, source)
        model = Mock()
        model.complete.return_value = "invalid"
        self.assertEqual(replay(self.report, self.docs, model)["counts"]["dense"], {"unverified": 1})
