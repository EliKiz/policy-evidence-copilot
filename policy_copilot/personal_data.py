"""Find personal data in questions, so it can be refused before any model or log sees it."""

import re

# shortcut: patterns only, and names need a cue such as "Mr." or "my name is".
# Use a local entity recognizer such as Presidio before sending questions to an outside model.
NAME = r"[^\W\d_a-z][\w'’-]+"
PATTERNS = {
    "an email address": re.compile(r"[^\s@]+@[^\s@]+\.\w+"),
    # Phone, card, account and document numbers. Dates such as 2026-12-25 have eight digits.
    "a long number": re.compile(r"\d(?:[ ().\-/]{0,2}\d){8,}"),
    "a name": re.compile(rf"\b(?:(?i:mr|mrs|ms|dr)\.?|(?i:(?:my|his|her|their|client's|customer's|member's) name is"
                         rf"|(?:client|customer|member|person|man|woman) (?:is )?(?:named|called)))\s+{NAME}"),
}


def find_personal_data(text):
    """Return the kinds of personal data in the text, never the values."""
    return [kind for kind, pattern in PATTERNS.items() if pattern.search(text)]
