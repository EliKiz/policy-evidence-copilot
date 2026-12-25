"""Find personal data in questions, so it can be refused before any model or log sees it."""

import re
from unicodedata import normalize

DATE = re.compile(r"(?<![\w-])(?:\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?(?![\w-])")
# One dash between two round amounts, such as "5000 - 10000", and no further digit groups.
# Other pairs can be phone or account numbers, such as "917-5551234".
AMOUNT = r"[1-9]\d{0,4}00(?:\.\d{2})?"
AMOUNT_RANGE = re.compile(rf"(?<![\d+(./-])(?<![\d)-] ){AMOUNT} ?- ?{AMOUNT}(?![\d./-]*\d| ?-? ?\(?\d)")
WORD = r"[^\W\d_][\w.'’-]*"
CAPITALIZED = r"(?=[^\W\d_a-z])" + WORD
# "My name is wrong on the card" is a policy question.
NOT_A_NAME = (r"(?!(?:not|no|now|still|too|the|on|in|out|wrong|incorrect|incorrectly|different|missing|"
              r"misspell?ed|spell?ed|spelt|written|printed|changed|changing)\b)")
# shortcut: patterns only, and names need a cue such as "Mr." or "my name is".
# Use a local entity recognizer such as Presidio before sending questions to an outside model.
PATTERNS = {
    "an email address": re.compile(r"[^\s@]+@[^\s@]+\.\w+"),
    # Phone, card, account and document numbers.
    "a long number": re.compile(r"\d(?:[ ().\-/]{0,3}\d){8,}"),
    "a name": re.compile(
        # "MS Word" and "300 ms" are not titles.
        rf"(?<!\d)(?<!\d )\b(?:[Mm]rs?|MRS?|[Mm]s|[Dd]r|DR)\b\.? {WORD}"
        rf"|\b(?i:(?:my|his|her|their|client's|customer's|member's) name is) (?i:{NOT_A_NAME}){WORD}"
        rf"|\b(?i:client|customer|member|person|man|woman) (?:is )?named {CAPITALIZED}"
        rf"|\b(?i:client|customer|member|person|man|woman) is called {CAPITALIZED}"),
}


def find_personal_data(text):
    """Return the kinds of personal data in the text, never the values."""
    # Pasted text brings non-breaking spaces, en dashes and full-width digits.
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", normalize("NFKC", text).replace("’", "'"))
    text = AMOUNT_RANGE.sub("a range", DATE.sub("a date", re.sub(r"\s+", " ", text)))
    return [kind for kind, pattern in PATTERNS.items() if pattern.search(text)]
