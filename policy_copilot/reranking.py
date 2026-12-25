"""Cross-encoder relevance ranking for retrieved question/passage pairs."""

import math


MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class MiniLMReranker:
    identity = {"id": MODEL_ID, "revision": MODEL_REVISION}

    def __init__(self):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError("Install the optional requirements/embeddings.txt dependencies") from error
        self.model = CrossEncoder(
            MODEL_ID,
            revision=MODEL_REVISION,
            device="cpu",
            token=False,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )

    def score(self, pairs):
        return (-self.model.predict(pairs, show_progress_bar=False, convert_to_numpy=True)).tolist()


def rerank_hits(question, candidates, scorer):
    """Reorder candidate hits by relevance, retaining their original fields and tie order."""
    if not candidates:
        return []
    scores = scorer.score([(question, hit.text) for hit in candidates])
    if len(scores) != len(candidates) or any(not math.isfinite(score) for score in scores):
        raise ValueError("The reranker must return one finite score per candidate")
    ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True)
    return [hit for _, hit in ranked]
