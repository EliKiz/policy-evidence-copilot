from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from policy_copilot.dense_retrieval import DenseRetriever
from policy_copilot.lexical import Retriever
from policy_copilot.validity import today, validity
from policy_copilot.web_library import restore_passages, save_snapshot

PASSAGES = [
    {"id": "old", "text": "The fee is 4 dollars.", "valid_to": "2024-12-31"},
    {"id": "now", "text": "The fee is 6 dollars.", "valid_from": "2025-01-01", "valid_to": "2026-12-31"},
    {"id": "next", "text": "The fee is 8 dollars.", "valid_from": "2027-01-01"},
    {"id": "undated", "text": "The fee is monthly."},
]


class ValidityTests(unittest.TestCase):
    def test_search_returns_only_passages_in_force_on_the_day(self):
        encoder = Mock(dimensions=2, identity={"id": "test"})
        encoder.encode.side_effect = lambda texts: [[1, 0]] * len(texts)
        vectors = [[1, 0]] * len(PASSAGES)
        searches = (("lexical", Retriever(PASSAGES)), ("dense", DenseRetriever(PASSAGES, encoder)),
                    ("dense", DenseRetriever.from_vectors(PASSAGES, encoder, vectors)))
        # The same index must follow the calendar, including both boundary days.
        for day, dated in (("2024-12-31", "old"), ("2025-01-01", "now"), ("2026-12-31", "now"), ("2027-01-01", "next")):
            for kind, search in searches:
                module = "lexical" if kind == "lexical" else "dense_retrieval"
                with self.subTest(day=day, kind=kind), patch(f"policy_copilot.{module}.today", return_value=day):
                    self.assertEqual({hit.source for hit in search.search("fee", k=9)}, {dated, "undated"})

    def test_rejects_unclear_dates(self):
        for dates in ({"valid_to": "31.12.2024"}, {"valid_to": "20241231"}, {"valid_to": "2024-13-01"}, {"valid_from": None},
                      {"valid_from": "2025-01-01", "valid_to": "2024-12-31"}):
            with self.subTest(dates=dates), self.assertRaisesRegex(ValueError, "fees#1"):
                validity({"id": "fees#1", "text": "b", **dates})

    def test_today_follows_the_calendar(self):
        with patch("policy_copilot.validity.date") as calendar:
            for day in ("2026-12-31", "2027-01-01"):
                calendar.today.return_value = date.fromisoformat(day)
                self.assertEqual(today(), day)

    def test_a_saved_library_keeps_its_dates(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "library.json"
            save_snapshot(path, PASSAGES)
            self.assertEqual(restore_passages(path), PASSAGES)


if __name__ == "__main__":
    unittest.main()
