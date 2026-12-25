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
                              "Account 0012-3456-78", "SSN 123-45-6789", "IBAN GB82 WEST 1234 5698 7654 32", "0917 - 555 - 0123",
                              "0917\u00a0555\u20130123", "Paid 2026-12-25 from 0012345678",
                              "Account 1234-56-78-9012", "(917) 555-1234", "917 555-1234", "+63 917-5551234", "Call 917-5551234",
                              "Call 917555-1234", "Account 123456-789012",
                              "917 - 555 - 1234", "Card 4111-1111-1111-1111"],
            "a name": ["Mr. Dela Cruz wants to close a deposit", "My name is Ana, can I open savings?",
                       "The client named Émile Roy lost a card", "my name is ana cruz", "mr. cruz called",
                       "Mr. J. Cruz", "MR CRUZ", "The client’s name is Ana", "The customer is called Ana"],
        }.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(find_personal_data(text), [kind])

    def test_accepts_every_evaluation_question_and_ordinary_numbers(self):
        questions = [row["question"] for name in ("queries.json", "held_out.json")
                     for row in json.loads((DATA / name).read_text(encoding="utf-8"))["queries"]]
        for text in [*questions, "Is 1,000,000 dollars allowed from 2026-12-25 to 2027-01-10?",
                     "What is the account called Premium Savings for?",
                     "Can I upload MS Word files?", "What happens after a customer called Support?",
                     "Was it open at 2026-12-25 14:30?", "From 25.12.2026 - 10.01.2027", "Is 300 ms normal?",
                     "Can I transfer 5000 - 10000 dollars?", "Is 5000–10000 allowed?",
                     "Fees for 1000.00 - 2000.00 dollars.", "Terms of 12-24 months, 5000-10000 dollars",
                     "My name is misspelled on the card", "Her name is not on the account", "Can I withdraw 20000 of 50000 dollars in 2027?"]:
            with self.subTest(text=text):
                self.assertEqual(find_personal_data(text), [])


if __name__ == "__main__":
    unittest.main()
