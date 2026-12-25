import json
from pathlib import Path
import tempfile
import time
import unittest

from policy_copilot.lexical import Retriever
from policy_copilot.ingest import MAX_CHARS, build_corpus, chunks, evidence_sentences, ingest


class IngestionTests(unittest.TestCase):
    def test_source_locations_and_long_lines(self):
        first = "Policy\n\n"
        text = first + "a" * (MAX_CHARS + 5)
        self.assertEqual(list(chunks(text)), [
            (1, 0, "Policy"),
            (3, len(first), "a" * MAX_CHARS),
            (3, len(first) + MAX_CHARS, "aaaaa"),
        ])

    def test_sentences_stay_whole_and_offsets_match(self):
        sentences = [f"Rule {i} lets a member of group {i} request a service at any branch "
                     f"{'after signing the form ' * (i % 4)}today." for i in range(60)]
        for separator in (" ", "\n"):
            with self.subTest(separator=separator):
                text = separator.join(sentences)
                result = list(chunks(text))
                self.assertGreater(len(result), 5)
                for line, offset, excerpt in result:
                    self.assertLessEqual(len(excerpt), MAX_CHARS)
                    self.assertTrue(excerpt.startswith("Rule ") and excerpt.endswith("today."))
                    self.assertEqual(text[offset:offset + len(excerpt)], excerpt)
                    self.assertEqual(line, text.count("\n", 0, offset) + 1)
                self.assertEqual(separator.join(item[2] for item in result), text)

    def test_sentence_ending_exactly_at_the_limit(self):
        first = "a" * (MAX_CHARS - 1) + "."
        self.assertEqual([item[2] for item in chunks(first + " Next one.")], [first, "Next one."])

    def test_boundary_fallbacks(self):
        words = ("word " * 150).strip()
        self.assertTrue(all(set(item[2].split()) == {"word"} for item in chunks(words)))
        items = "\n".join(f"{i}. item without final punctuation" for i in range(1, 40))
        for _, _, excerpt in chunks(items):
            self.assertRegex(excerpt, r"^\d+\. item")
            self.assertTrue(excerpt.endswith("punctuation"))
        for marker in ("1.9.", "a.", "iv.", "- 9.", "Section 9."):
            with self.subTest(marker=marker):
                clauses = "\n".join(f"{marker} Members may ask staff for help with this subject today."
                                    for _ in range(40))
                result = list(chunks(clauses))
                self.assertGreater(len(result), 3)
                for _, _, excerpt in result:
                    self.assertTrue(excerpt.startswith(marker) and excerpt.endswith("today."))
        quoted = 'He said "stop." ' * 60
        self.assertTrue(all(item[2].endswith('"stop."') for item in chunks(quoted)))

    def test_repeated_roman_markers_keep_the_rule_and_stop_at_normal_text(self):
        rule = "i. " * 150 + "Bring your pass."
        text = rule + " Go to desk 2. Show ID."
        self.assertEqual(list(evidence_sentences(text)), [rule, "Go to desk 2.", "Show ID."])
        self.assertEqual(next(chunks(text + " " + "x" * MAX_CHARS))[2], text)

    def test_long_single_line_is_scanned_only_near_the_chunk(self):
        text = "a. " * 1_000_000
        started = time.perf_counter()
        for _ in zip(range(2_000), chunks(text)):
            pass
        self.assertLess(time.perf_counter() - started, 2)

    def test_stable_searchable_passages_and_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            policy = root / "Door #1.md"
            policy.write_bytes(b"\xef\xbb\xbf\r\nThe lobby opens at noon.")
            notes = root / "notes.TXT"
            notes.write_text("Parking is free.", encoding="utf-8")
            output = root / "cache" / "corpus.json"
            self.assertEqual(ingest([notes, policy], output), 2)
            corpus = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(corpus, build_corpus([policy, notes]))
            hit = Retriever(corpus["passages"]).search("lobby")[0]
            self.assertEqual(hit.source, "Door%20%231.md#L2-C1")
            self.assertEqual(hit.text, "The lobby opens at noon.")
            policy.write_text("The lobby is closed.", encoding="utf-8")
            ingest([policy], output)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), build_corpus([policy]))

    def test_invalid_inputs_preserve_previous_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "hours.txt"
            path.write_text("Open daily.", encoding="utf-8")
            output = root / "corpus.json"
            ingest([path], output)
            original = output.read_bytes()
            with self.assertRaisesRegex(ValueError, "Duplicate filename"):
                ingest([path, path], output)
            for content in (b" ", b"\xff", b"\x00abc"):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    ingest([path], output)
                self.assertEqual(output.read_bytes(), original)
