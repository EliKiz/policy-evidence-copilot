"""Dates on which a passage is in force, kept next to its vector."""

from datetime import date

FIRST, LAST = "1900-01-01", "9999-12-31"


def validity(passage):
    """Return the first and last day in force. A passage without dates is always in force."""
    start, end = passage.get("valid_from", FIRST), passage.get("valid_to", LAST)
    for day in (start, end):
        # ISO dates in this one form can be compared as text.
        try:
            valid = date.fromisoformat(day).isoformat() == day
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"Use YYYY-MM-DD validity dates for {passage['id']}")
    if start > end:
        raise ValueError(f"The validity of {passage['id']} ends before it starts")
    return start, end


def today():
    return date.today().isoformat()
