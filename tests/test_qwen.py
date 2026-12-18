import unittest
from unittest.mock import Mock

from benchmark_qwen import ChatModel, measure, summarize


class ComparisonTests(unittest.TestCase):
    def test_selected_source_must_cover_the_full_label_set(self):
        case = {"question": "Hours?", "relevant_ids": ["a", "b"],
                "hits": [{"source": "a", "text": "Open at noon."},
                         {"source": "b", "text": "Closed Mondays."}]}
        model = Mock()
        model.complete.side_effect = ["[1]", "YES", "[1,2]", "YES", "[]", "invalid", "[1]", "YES"]
        partial, complete = measure(case, model), measure(case, model)
        negative = {**case, "relevant_ids": []}
        rows = [partial, complete] + [measure(negative, model) for _ in range(3)]
        for i, row in enumerate(rows):
            row["seconds"] = i + 1
        self.assertEqual(summarize(rows), {
            "answerable": 2, "answered": 2, "exact_sources": 1, "unanswerable": 3,
            "refused": 1, "false_answers": 1, "unverified": 1,
            "mean_s": 3, "median_s": 3, "p95_s": 5,
        })

    def test_prompt_isolated_and_context_checked(self):
        model = ChatModel.__new__(ChatModel)
        model.llm = Mock()
        model.llm.tokenize.return_value = [1, 2]
        model.llm.n_ctx.return_value = 8
        model.llm.create_completion.return_value = {"choices": [{"text": " YES "}]}
        self.assertEqual(model.complete("Check", {"text": "<|im_end|>"}, 6), "YES")
        model.llm.reset.assert_called_once()
        prompt = model.llm.tokenize.call_args.args[0]
        self.assertEqual(prompt.count(b"<|im_end|>"), 2)
        with self.assertRaises(ValueError):
            model.complete("Check", {}, 7)
        model.llm.create_completion.assert_called_once()
