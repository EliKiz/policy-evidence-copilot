"""Pretrained sentence embeddings and exact cosine search for small corpora."""

import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from policy_copilot.access import allowed_roles, visible
from policy_copilot.lexical import Hit
from policy_copilot.validity import today, validity


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class MiniLMEncoder:
    dimensions = 384
    identity = {"id": MODEL_ID, "revision": MODEL_REVISION}

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError("Install the optional requirements/embeddings.txt dependencies") from error
        self.model = SentenceTransformer(
            MODEL_ID,
            revision=MODEL_REVISION,
            device="cpu",
            token=False,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )

    def encode(self, texts):
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True).tolist()


def unit_vectors(rows, count, dimensions):
    if len(rows) != count:
        raise ValueError("Unexpected number of embeddings")
    vectors = []
    for row in rows:
        if len(row) != dimensions:
            raise ValueError("Unexpected embedding dimension")
        norm = math.hypot(*row)
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Embeddings must be finite nonzero vectors")
        vectors.append(tuple(value / norm for value in row))
    return vectors


class DenseRetriever:
    def __init__(self, documents, encoder, cache_path=None):
        self.documents = tuple((document["id"], document["text"]) for document in documents)
        if len({source for source, _ in self.documents}) != len(self.documents):
            raise ValueError("Duplicate source IDs")
        self.validity = [validity(document) for document in documents]
        self.roles = [allowed_roles(document) for document in documents]
        self.index = None
        self.encoder = encoder
        self.metadata = {**encoder.identity, "dimensions": encoder.dimensions}
        self.vectors = self._load_or_encode(Path(cache_path) if cache_path is not None else None)

    @classmethod
    def from_vectors(cls, documents, encoder, vectors):
        """Attach validated worker vectors without encoding the documents again."""
        instance = cls.__new__(cls)
        instance.documents = tuple((document["id"], document["text"]) for document in documents)
        if len({source for source, _ in instance.documents}) != len(instance.documents):
            raise ValueError("Duplicate source IDs")
        instance.validity = [validity(document) for document in documents]
        instance.roles = [allowed_roles(document) for document in documents]
        instance.encoder = encoder
        instance.metadata = {**encoder.identity, "dimensions": encoder.dimensions}
        instance.index = None
        instance.vectors = unit_vectors(vectors, len(instance.documents), encoder.dimensions)
        return instance

    def _load_or_encode(self, path):
        signature = {
            "format": 1,
            "model": self.metadata,
            "documents": self.documents,
        }
        key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode("utf-8")).hexdigest()
        if path is not None:
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if cached["fingerprint"] == key:
                    return unit_vectors(cached["vectors"], len(self.documents), self.encoder.dimensions)
            except (OSError, TypeError, ValueError, KeyError, OverflowError):
                # A missing or invalid cache can be rebuilt from the input documents.
                pass
        texts = [text for _, text in self.documents]
        encoded = self.encoder.encode(texts) if texts else []
        vectors = unit_vectors(encoded, len(texts), self.encoder.dimensions)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    json.dump({"fingerprint": key, "model": self.metadata, "vectors": vectors}, stream)
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return vectors

    def search(self, question, k=5, role=None):
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer")
        if not self.documents or not question.strip():
            return []
        backend = self.index if self.index is not None else self
        return backend.search_vector(self.encode_query(question), k, role)

    def encode_query(self, question):
        return unit_vectors(self.encoder.encode([question]), 1, self.encoder.dimensions)[0]

    def search_vector(self, query, k, role=None):
        hits, day = [], today()
        for (source, text), vector, (start, end), roles in zip(
                self.documents, self.vectors, self.validity, self.roles, strict=True):
            if not start <= day <= end or not visible(roles, role):
                continue
            similarity = math.fsum(a * b for a, b in zip(query, vector, strict=True))
            hits.append(Hit(source, text, max(-1.0, min(1.0, similarity))))
        return sorted(hits, key=lambda hit: (-hit.score, hit.source))[:k]
