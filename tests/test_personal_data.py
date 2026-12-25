import json
from pathlib import Path
import unittest

from policy_copilot.personal_data import find_personal_data

DATA = Path(__file__).resolve().parents[1] / "data" / "retrieval_v2"


class PersonalDataTests(unittest.TestCase):
    def test_finds_contact_details_long_numbers_and_introduced_names(self):
        for kind, texts in {
            "an email address": ["Write to juan.delacruz@example.com about the deposit"],
            "a long number": ["Call +63 917 555 0123", "Her phone is (0917) 555-0123", "Card 4111 1111 1111 1111",
                              "Account 0012-3456-78", "SSN 123-45-6789", "IBAN GB82 WEST 1234 5698 7654 32"],
            "a name": ["Mr. Dela Cruz wants to close a deposit", "My name is Ana, can I open savings?",
                       "The client named Émile Roy lost a card"],
        }.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(find_personal_data(text), [kind])

    def test_accepts_every_evaluation_question_and_ordinary_numbers(self):
        questions = [row["question"] for name in ("queries.json", "held_out.json")
                     for row in json.loads((DATA / name).read_text(encoding="utf-8"))["queries"]]
        for text in [*questions, "Is 1,000,000 dollars allowed from 2026-12-25 to 2027-01-10?",
                     "What is the account called Premium Savings for?", "Can I withdraw 20000 of 50000 dollars in 2027?"]:
            with self.subTest(text=text):
                self.assertEqual(find_personal_data(text), [])


if __name__ == "__main__":
    unittest.main()
