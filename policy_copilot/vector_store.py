"""Exact cosine search over the same normalized vectors as the local scan."""

import hashlib
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from policy_copilot.lexical import Hit


def request(path, body=None, method="GET"):
    data = None if body is None else json.dumps(body).encode()
    req = Request("http://qdrant:6333/" + path, data=data, method=method,
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        return json.load(response)["result"]


class QdrantIndex:
    def __init__(self, dense):
        self.documents = dense.documents
        digest = hashlib.sha256(json.dumps(dense.metadata, sort_keys=True).encode())
        for doc, vector in zip(self.documents, dense.vectors, strict=True):
            digest.update(json.dumps([doc, vector]).encode())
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
            points = [{"id": i, "vector": v}
                      for i, v in enumerate(dense.vectors[start:start + 128], start)]
            request(self.path + "/points?wait=true", {"points": points}, "PUT")

    def search_vector(self, query, k):
        result = request(self.path + "/points/query", {
            "query": query, "limit": k, "params": {"exact": True},
            "with_payload": False, "with_vector": False,
        }, "POST")
        hits = [Hit(*self.documents[row["id"]], row["score"]) for row in result["points"]]
        if len(hits) != min(k, len(self.documents)):
            raise RuntimeError("Incomplete Qdrant search result")
        return sorted(hits, key=lambda hit: (-hit.score, hit.source))
