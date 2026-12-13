import json
from pathlib import Path
import tempfile
import unittest

from copilot import Retriever
from ingest import MAX_CHARS, build_corpus, chunks, ingest


class IngestionTests(unittest.TestCase):
    def test_source_locations_and_long_lines(self):
        first = "Policy\n\n"
        text = first + "a" * (MAX_CHARS + 5)
        self.assertEqual(list(chunks(text)), [
            (1, 0, "Policy"),
            (3, len(first), "a" * MAX_CHARS),
            (3, len(first) + MAX_CHARS, "aaaaa"),
        ])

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
