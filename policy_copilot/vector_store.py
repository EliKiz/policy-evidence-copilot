"""Exact cosine search over the same normalized vectors as the local scan."""

import hashlib
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from policy_copilot.access import EVERYONE, visible
from policy_copilot.lexical import Hit
from policy_copilot.validity import today


def request(path, body=None, method="GET"):
    data = None if body is None else json.dumps(body).encode()
    req = Request("http://qdrant:6333/" + path, data=data, method=method,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)["result"]


class QdrantIndex:
    def __init__(self, dense):
        self.documents = dense.documents
        self.validity = dense.validity
        self.roles = dense.roles
        digest = hashlib.sha256(json.dumps(dense.metadata, sort_keys=True).encode())
        for row in zip(self.documents, dense.vectors, self.validity, self.roles, strict=True):
            digest.update(json.dumps(row).encode())
        self.path = "collections/policy_" + digest.hexdigest()
        for attempt in range(30):
            try:
                exists = request(self.path + "/exists")["exists"]
                break
            except URLError:
                if attempt == 29:
                    raise
                time.sleep(1)
        if not exists:
            request(self.path, {"vectors": {"size": dense.encoder.dimensions,
                                            "distance": "Cosine"}}, "PUT")
        # Replay all batches so interrupted uploads cannot leave a partial index.
        for start in range(0, len(dense.vectors), 128):
            points = [{"id": i, "vector": dense.vectors[i],
                       "payload": {"valid_from": self.validity[i][0], "valid_to": self.validity[i][1],
                                   "allowed_roles": self.roles[i]}}
                      for i in range(start, min(start + 128, len(dense.vectors)))]
            request(self.path + "/points?wait=true", {"points": points}, "PUT")

    def search_vector(self, query, k, role=None):
        day = today()
        result = request(self.path + "/points/query", {
            "query": query, "limit": k, "params": {"exact": True},
            "filter": {"must": [{"key": "valid_from", "range": {"lte": day}},
                                {"key": "valid_to", "range": {"gte": day}},
                                {"key": "allowed_roles",
                                 "match": {"any": [EVERYONE] + ([role] if role else [])}}]},
            "with_payload": False, "with_vector": False,
        }, "POST")
        hits = [Hit(*self.documents[row["id"]], row["score"]) for row in result["points"]]
        expected = sum(start <= day <= end and visible(roles, role)
                       for (start, end), roles in zip(self.validity, self.roles, strict=True))
        # Check again here: a mistake in the filter must stop the answer, not open a document.
        if any(not visible(self.roles[row["id"]], role) for row in result["points"]):
            raise RuntimeError("Qdrant returned a passage outside the caller's role")
        if len(hits) != min(k, expected):
            raise RuntimeError("Incomplete Qdrant search result")
        return sorted(hits, key=lambda hit: (-hit.score, hit.source))
