"""Offline evidence retrieval baseline; no LLM and no external requests."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

DATA = Path(__file__).parent / "data" / "policies.json"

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
        self.documents = documents
        self.terms = [Counter(tokens(d["text"])) for d in documents]
        frequency = Counter(t for c in self.terms for t in c)
        self.idf = {t: math.log(1 + len(documents) / (1 + n)) for t, n in frequency.items()}

    def search(self, question, k=3):
        if k < 1:
            raise ValueError("k must be positive")
        query = set(tokens(question))
        scored = []
        for d, counts in zip(self.documents, self.terms):
            overlap = query & counts.keys()
            score = sum(self.idf[t] * counts[t] / (counts[t] + 1) for t in overlap)
            if score:
                scored.append(Hit(d["id"], d["text"], score))
        return sorted(scored, key=lambda h: (-h.score, h.source))[:k]

    def answer(self, question):
        hits = self.search(question)
        if not hits:
            return {"status": "abstained", "evidence": [], "message": "No matching evidence. Ask a reviewer."}
        return {"status": "evidence_only", "evidence": [
            {"source": h.source, "quote": h.text, "score": round(h.score, 6)} for h in hits],
            "message": "Retrieved excerpts; relevance requires human review."}

def load():
    return Retriever(json.loads(DATA.read_text()))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    print(json.dumps(load().answer(parser.parse_args().question), indent=2))
