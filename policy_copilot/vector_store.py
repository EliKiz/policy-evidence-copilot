"""Exact cosine search over the same normalized vectors as the local scan."""

import hashlib
import json
import math
import time
from urllib.error import HTTPError, URLError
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
        self.vectors, self.dimensions = dense.vectors, dense.encoder.dimensions
        self.build()

    def build(self):
        self.ready = False
        for attempt in range(30):
            try:
                exists = request(self.path + "/exists")["exists"]
                break
            except URLError:
                if attempt == 29:
                    raise
                time.sleep(1)
        if not exists:
            request(self.path, {"vectors": {"size": self.dimensions,
                                            "distance": "Cosine"}}, "PUT")
        # Replay all batches so interrupted uploads cannot leave a partial index.
        for start in range(0, len(self.vectors), 128):
            points = [{"id": i, "vector": self.vectors[i],
                       "payload": {"valid_from": self.validity[i][0], "valid_to": self.validity[i][1],
                                   "allowed_roles": self.roles[i]}}
                      for i in range(start, min(start + 128, len(self.vectors)))]
            request(self.path + "/points?wait=true", {"points": points}, "PUT")
        self.ready = True

    def search_vector(self, query, k, role=None):
        day = today()
        body = {
            "query": query, "limit": k, "params": {"exact": True},
            "filter": {"must": [{"key": "valid_from", "range": {"lte": day}},
                                {"key": "valid_to", "range": {"gte": day}},
                                {"key": "allowed_roles",
                                 "match": {"any": [EVERYONE] + ([role] if role else [])}}]},
            "with_payload": False, "with_vector": False,
        }
        # Qdrant keeps the index in memory and loses it on a restart.
        if not self.ready:
            self.build()
        try:
            result = request(self.path + "/points/query", body, "POST")
        except HTTPError as error:
            if error.code != 404:
                raise
            self.build()
            result = request(self.path + "/points/query", body, "POST")
        expected = sum(start <= day <= end and visible(roles, role)
                       for (start, end), roles in zip(self.validity, self.roles, strict=True))
        # Verify the server's filter and identity guarantees before using a passage.
        seen, hits = set(), []
        for row in result["points"]:
            index = row.get("id")
            if type(index) is not int or not 0 <= index < len(self.documents) or index in seen:
                raise RuntimeError("Invalid or repeated Qdrant point ID")
            seen.add(index)
            if not visible(self.roles[index], role):
                raise RuntimeError("Qdrant returned a passage outside the caller's role")
            start, end = self.validity[index]
            if not start <= day <= end:
                raise RuntimeError("Qdrant returned a passage outside its validity period")
            score = row.get("score")
            if type(score) not in (float, int) or not math.isfinite(score):
                raise RuntimeError("Invalid Qdrant similarity score")
            hits.append(Hit(*self.documents[index], score))
        if len(hits) != min(k, expected):
            raise RuntimeError("Incomplete Qdrant search result")
        return sorted(hits, key=lambda hit: (-hit.score, hit.source))
