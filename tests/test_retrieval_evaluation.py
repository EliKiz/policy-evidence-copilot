from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.retrieval import (
    MAX_MISSED, build_report, check_development, evaluate, evidence_changes,
    first_hit_rank_changes, load_dataset, main,
)


class StubEncoder:
    dimensions = 2
    identity = {"id": "benchmark-test", "revision": "fixture-v1"}

    def encode(self, texts):
        return [[1.0, 1.0] for _ in texts]


class RetrievalBenchmarkTests(unittest.TestCase):
    def test_physical_copies_take_positions_without_duplicate_credit(self):
        corpus = {"version": "v1", "passages": [{"id": "a"}, {"id": "b"}, {"id": "c"},
                  {"id": "a2", "duplicate_of": "a"}, {"id": "b2", "duplicate_of": "b"}]}
        labels = {"split": "development", "queries": [
            {"id": "q", "question": "When?", "relevant_ids": ["b", "c"]}]}
        ranking = [["a", "a2", "b2", "b"]]
        report = build_report(corpus, labels, "lexical", ranking, ranking)
        self.assertEqual(report["queries"][0]["reciprocal_rank_at_5"], 1 / 3)
        self.assertEqual(report["ranking"]["mrr_at_5"], 1 / 3)
        self.assertEqual(report["ranking"]["recall_at_5"], 0.5)
        self.assertEqual(report["ranking"]["candidate_recall_at_20"], 0.5)

    def test_development_gate_limits_questions_that_miss_relevant_passages(self):
        corpus = {"version": "v1", "passages": [{"id": key} for key in "abcdef"]
                  + [{"id": "copy of b", "duplicate_of": "b"}]}
        labels = {"split": "development", "queries": [
            {"id": "both", "question": "q", "relevant_ids": ["a", "b"]},
            {"id": "unanswerable", "question": "q", "relevant_ids": []},
        ]}

        def report(ranked):
            return build_report(corpus, labels, "dense_reranked", [ranked] * 2, [ranked] * 2)

        check_development(report(["a", "c", "d", "e", "b"]))
        check_development(report(["a", "c", "d", "e", "copy of b", "b"]))
        missed = report(["a", "c", "d", "e", "f", "b"])
        missed["queries"] = missed["queries"][:1] * MAX_MISSED
        check_development(missed)
        missed["queries"] += missed["queries"][:1]
        with self.assertRaisesRegex(ValueError, "both"):
            check_development(missed)
        labels["split"] = "held-out"
        with self.assertRaises(ValueError):
            check_development(report(["a", "b"]))

    def test_compare_cli_reports_two_retrievers_on_the_same_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "index.json"
            output = io.StringIO()
            with (
                patch("policy_copilot.dense_retrieval.MiniLMEncoder", return_value=StubEncoder()),
                patch("sys.argv", ["evaluation.retrieval", "--retriever", "compare", "--index", str(index)]),
                redirect_stdout(output),
            ):
                main()
            self.assertTrue(index.is_file())

        comparison = json.loads(output.getvalue())
        self.assertEqual(set(comparison), {"lexical", "dense"})
        lexical, dense = comparison["lexical"], comparison["dense"]
        self.assertEqual(lexical["dataset_version"], dense["dataset_version"])
        self.assertEqual([q["id"] for q in lexical["queries"]], [q["id"] for q in dense["queries"]])
        self.assertEqual(dense["embedding_model"], {**StubEncoder.identity, "dimensions": 2})
        self.assertEqual(dense["retriever"], "dense")

    def test_evidence_changes_include_swaps_even_when_recall_is_unchanged(self):
        corpus = {"passages": [{"id": key} for key in "abc"] + [{"id": "copy", "duplicate_of": "a"}]}
        before = [
            {"id": "swap", "relevant_ids": ["a", "b"], "top_five": ["copy", "a", "c"]},
            {"id": "same", "relevant_ids": ["a"], "top_five": ["a"]},
            {"id": "unknown", "relevant_ids": [], "top_five": ["b"]},
        ]
        after = [dict(row, top_five=ids) for row, ids in zip(before, [["b"], ["copy"], ["a"]])]
        self.assertEqual(evidence_changes(corpus, before, after), [
            {"id": "swap", "gained": ["b"], "lost": ["a"]},
        ])
        with self.assertRaisesRegex(ValueError, "matching query IDs"):
            evidence_changes(corpus, before, reversed(after))

    def test_first_hit_changes_explain_reordering_and_top_five_misses(self):
        corpus = {"version": "v1", "passages": [{"id": key} for key in "abcde"] + [
            {"id": "x", "duplicate_of": "a"}, {"id": "y", "duplicate_of": "b"},
        ]}
        cases = [
            # Both copies of the distractor occupy a rank. A copy of b counts as a hit.
            ("down", ["b"], "baxcdey", "axycdeb"),
            ("up", ["b"], "acdyexb", "bacyedx"),
            ("enter", ["b"], "axcdeby", "axcdbye"),
            ("leave", ["b"], "abxcdye", "axcdeyb"),
            ("swap", ["b"], "baycdex", "yabcdex"),
            ("miss", ["b"], "axcdeby", "edcxaby"),
            ("unknown", [], "abxcdey", "baxcdey"),
        ]
        labels = {"split": "development", "queries": [
            {"id": key, "question": key, "relevant_ids": ids} for key, ids, _, _ in cases
        ]}
        dense = [list(before) for _, _, before, _ in cases]
        reranked = [list(after) for _, _, _, after in cases]
        before = build_report(corpus, labels, "dense", dense, dense)["queries"]
        after = build_report(corpus, labels, "dense_reranked", dense, reranked)["queries"]
        self.assertEqual(first_hit_rank_changes(before, after), [
            {"id": "down", "before": 1, "after": 3},
            {"id": "up", "before": 4, "after": 1},
            {"id": "enter", "before": None, "after": 5},
            {"id": "leave", "before": 2, "after": None},
        ])
        with self.assertRaises(ValueError):
            first_hit_rank_changes(before, after[:-1])
        with self.assertRaisesRegex(ValueError, "matching relevance labels"):
            first_hit_rank_changes(before, [dict(after[0], relevant_ids=["a"]), *after[1:]])

    def test_rerank_cli_scores_exactly_the_original_dense_candidates(self):
        corpus, _ = load_dataset()
        texts = {passage["id"]: passage["text"] for passage in corpus["passages"]}
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("policy_copilot.dense_retrieval.MiniLMEncoder", return_value=StubEncoder()),
            patch("policy_copilot.reranking.MiniLMReranker") as reranker,
            patch("sys.argv", [
                "evaluation.retrieval", "--retriever", "compare", "--rerank",
                "--index", str(Path(tmp) / "index.json"),
            ]),
            redirect_stdout(output),
        ):
            reranker.return_value.identity = {"id": "reranker-test", "revision": "fixture-v1"}
            score = reranker.return_value.score
            score.side_effect = lambda pairs: list(range(len(pairs)))
            main()

        comparison = json.loads(output.getvalue())
        self.assertEqual(set(comparison), {"lexical", "dense", "dense_reranked"})
        dense, reranked = comparison["dense"], comparison["dense_reranked"]
        self.assertIn("evidence_changes_at_5", reranked)
        self.assertTrue(reranked["first_hit_rank_changes_at_5"])
        self.assertEqual(dense["ranking"]["candidate_recall_at_20"], reranked["ranking"]["candidate_recall_at_20"])
        self.assertGreaterEqual(reranked["mean_query_latency_ms"], dense["mean_query_latency_ms"])
        for before, after, call in zip(dense["queries"], reranked["queries"], score.call_args_list, strict=True):
            self.assertEqual(before["id"], after["id"])
            candidates = before["candidate_ids_at_20"]
            self.assertEqual(len(candidates), 20)
            self.assertEqual(candidates, after["candidate_ids_at_20"])
            self.assertEqual(before["top_five"], candidates[:5])
            self.assertEqual(after["top_five"], list(reversed(candidates))[:5])
            self.assertEqual(call.args[0], [(before["question"], texts[source]) for source in candidates])

    def test_held_out_queries_are_separate_and_use_the_same_corpus(self):
        corpus, dev = load_dataset(split="development")
        other_corpus, held = load_dataset(split="held-out")
        self.assertEqual(corpus, other_corpus)
        for field in ("id", "question"):
            seen = {" ".join(q[field].casefold().split()) for q in dev["queries"]}
            fresh = [" ".join(q[field].casefold().split()) for q in held["queries"]]
            self.assertTrue(seen.isdisjoint(fresh))
            self.assertEqual(len(set(fresh)), len(fresh))

    def test_held_out_compare_cli_uses_identical_questions_and_dense_shortlists(self):
        output = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("policy_copilot.dense_retrieval.MiniLMEncoder", return_value=StubEncoder()),
            patch("policy_copilot.reranking.MiniLMReranker") as reranker,
            patch("sys.argv", ["evaluation.retrieval", "--retriever", "compare", "--rerank",
                               "--split", "held-out", "--index", str(Path(tmp) / "index.json")]),
            redirect_stdout(output),
        ):
            reranker.return_value.identity = {"id": "stub"}
            reranker.return_value.score.side_effect = lambda pairs: list(range(len(pairs)))
            main()
        reports = json.loads(output.getvalue())
        _, labels = load_dataset(split="held-out")
        self.assertEqual(set(reports), {"lexical", "dense", "dense_reranked"})
        for report in reports.values():
            self.assertEqual(report["split"], "held-out")
            self.assertEqual(report["answerable_count"], 16)
            self.assertEqual(report["unanswerable_count"], 4)
            self.assertEqual([q["id"] for q in report["queries"]], [q["id"] for q in labels["queries"]])
        for before, after in zip(reports["dense"]["queries"], reports["dense_reranked"]["queries"], strict=True):
            self.assertEqual(before["candidate_ids_at_20"], after["candidate_ids_at_20"])

    def test_rejects_an_unknown_retrieval_method(self):
        with self.assertRaisesRegex(ValueError, "Unsupported retriever"):
            evaluate(method="invalid")

    def test_report_separates_ranking_from_unanswerable_candidates(self):
        result = evaluate()
        self.assertEqual(result["split"], "development")
        self.assertGreater(result["passage_count"], 20)
        answerable = [query for query in result["queries"] if query["relevant_ids"]]
        unanswerable = [query for query in result["queries"] if not query["relevant_ids"]]
        self.assertTrue(any(len(query["relevant_ids"]) > 1 for query in answerable))
        self.assertTrue(unanswerable)
        query_metrics = {"hit_at_5", "recall_at_5", "reciprocal_rank_at_5"}
        for query in answerable:
            self.assertLessEqual(query_metrics, query.keys())
        for query in unanswerable:
            self.assertTrue(query_metrics.isdisjoint(query))
        self.assertEqual(
            result["ranking"].keys(),
            {"hit_at_5", "recall_at_5", "mrr_at_5", "candidate_recall_at_20"},
        )
        for value in result["ranking"].values():
            self.assertTrue(0.0 <= value <= 1.0)
        self.assertEqual(result["answerable_count"], len(answerable))
        self.assertEqual(result["unanswerable_count"], len(unanswerable))
        self.assertEqual(
            result["unanswerable_with_candidates"],
            sum(query["has_candidates"] for query in unanswerable),
        )

    def test_documented_lexical_snapshot(self):
        result = evaluate()
        self.assertEqual(result["dataset_version"], "riverglass-retrieval-v2")
        self.assertAlmostEqual(result["ranking"]["hit_at_5"], 61 / 73)
        self.assertAlmostEqual(result["ranking"]["recall_at_5"], 59.5 / 73)
        self.assertAlmostEqual(result["ranking"]["candidate_recall_at_20"], 70 / 73)
        closed_account = next(query for query in result["queries"] if query["id"] == "q12")
        self.assertEqual(closed_account["hit_at_5"], 0.0)

    def test_rejects_invalid_labels_and_missing_split(self):
        corpus, labels = load_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
            query_file = directory / "queries.json"
            missing_split = dict(labels)
            del missing_split["split"]
            query_file.write_text(json.dumps(missing_split), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "query split"):
                load_dataset(directory)

            relevant = labels["queries"][0]["relevant_ids"][0]
            for ids, message in [
                (["missing-passage"], "Unknown relevant passage ID"),
                ([relevant, relevant], "Duplicate relevant passage ID"),
            ]:
                with self.subTest(message=message):
                    labels["queries"][0]["relevant_ids"] = ids
                    query_file.write_text(json.dumps(labels), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_dataset(directory)

    def test_rejects_passage_and_query_integrity_errors(self):
        corpus, labels = load_dataset()
        passages = corpus["passages"]
        queries = labels["queries"]
        cases = [
            ({**corpus, "version": "earlier"}, labels, "same version"),
            ({**corpus, "passages": [*passages, passages[0]]}, labels, "Duplicate passage ID"),
            ({**corpus, "passages": passages[:5]}, labels, "more than five passages"),
            ({**corpus, "passages": [{"id": "broken"}]}, labels, "non-empty ID and text"),
            ({**corpus, "passages": [*passages, {"id": "copy", "text": "Changed.", "duplicate_of": passages[0]["id"]}]},
             labels, "must repeat the text"),
            (corpus, {**labels, "queries": [*queries, queries[0]]}, "Duplicate query ID"),
            (corpus, {**labels, "queries": [{"id": "broken", "question": ""}]},
             "non-empty ID and question"),
            (corpus, {**labels, "queries": [{"id": "broken", "question": "Example?"}]},
             "must list its relevant passage IDs"),
            (corpus, {**labels, "queries": [q for q in queries if not q["relevant_ids"]]},
             "requires answerable queries"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for case_corpus, case_labels, message in cases:
                with self.subTest(message=message):
                    (directory / "corpus.json").write_text(json.dumps(case_corpus), encoding="utf-8")
                    (directory / "queries.json").write_text(json.dumps(case_labels), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_dataset(directory)
