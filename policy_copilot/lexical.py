"""Lexical search over passages, used as an offline baseline."""

from collections import Counter
from dataclasses import dataclass
import math
import re

from policy_copilot.access import allowed_roles, visible
from policy_copilot.validity import today, validity


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class Hit:
    source: str
    text: str
    score: float


class Retriever:
    def __init__(self, documents):
        ids = [d["id"] for d in documents]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate source IDs")
        # This baseline knows no callers, so it leaves out every passage limited to a role.
        documents = [d for d in documents if visible(allowed_roles(d), None)]
        self.documents = documents
        self.validity = [validity(d) for d in documents]
        self.terms = [Counter(tokens(d["text"])) for d in documents]
        frequency = Counter(t for c in self.terms for t in c)
        self.idf = {t: math.log(1 + len(documents) / (1 + n)) for t, n in frequency.items()}

    def search(self, question, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        query = set(tokens(question))
        scored, day = [], today()
        for d, counts, (start, end) in zip(self.documents, self.terms, self.validity):
            if not start <= day <= end:
                continue
            overlap = query & counts.keys()
            score = sum(self.idf[t] * counts[t] / (counts[t] + 1) for t in overlap)
            if score:
                scored.append(Hit(d["id"], d["text"], score))
        return sorted(scored, key=lambda h: (-h.score, h.source))[:k]
