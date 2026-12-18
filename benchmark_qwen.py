"""Compare two CPU-only Qwen models against one frozen set of Riverglass hits."""

import hashlib
import json
import math
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

from benchmark_retrieval import load_dataset
from copilot import Hit
from dense_retrieval import DenseRetriever, MiniLMEncoder
from model_answers import answer_from_evidence
from reranking import MiniLMReranker, rerank_hits

REVISIONS = {
    "1.5B": "91cad51170dc346986eccefdc2dd33a9da36ead9",
    "7B": "bb5d59e06d9551d752d08b292a50eb208b07ab1f",
}


def prepare():
    corpus, development = load_dataset(split="development")
    search = DenseRetriever(corpus["passages"], MiniLMEncoder())
    reranker = MiniLMReranker()
    rows = []
    for labels in (development, load_dataset(split="held-out")[1]):
        for case in labels["queries"]:
            question = case["question"]
            hits = rerank_hits(question, search.search(question, k=20), reranker)[:5]
            rows.append({**case, "split": labels["split"],
                         "hits": [{"source": hit.source, "text": hit.text} for hit in hits]})
    return rows


def download(size):
    from huggingface_hub import hf_hub_download

    suffixes = [""] if size == "1.5B" else ["-00001-of-00002", "-00002-of-00002"]
    files = [hf_hub_download(
        repo_id=f"Qwen/Qwen2.5-{size}-Instruct-GGUF", revision=REVISIONS[size], token=False,
        filename=f"qwen2.5-{size.lower()}-instruct-q4_k_m{suffix}.gguf",
    ) for suffix in suffixes]
    return files[0]  # llama.cpp opens the second shard next to the first.


class ChatModel:
    def __init__(self, path):
        from llama_cpp import Llama

        self.llm = Llama(model_path=path, n_ctx=4096, n_threads=3, n_threads_batch=3,
                         n_gpu_layers=0, verbose=False, seed=42)

    def complete(self, instruction, data, limit):
        payload = json.dumps(data, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
        prompt = (f"<|im_start|>system\n{instruction}<|im_end|>\n"
                  f"<|im_start|>user\n{payload}<|im_end|>\n<|im_start|>assistant\n")
        self.llm.reset()
        tokens = self.llm.tokenize(prompt.encode(), add_bos=False, special=True)
        if len(tokens) + limit > self.llm.n_ctx():
            raise ValueError("Prompt exceeds benchmark context")
        output = self.llm.create_completion(tokens, temperature=0, max_tokens=limit, stop=["<|im_end|>"])
        return output["choices"][0]["text"].strip()


def measure(case, model):
    hits = [Hit(hit["source"], hit["text"], 0.0) for hit in case["hits"]]
    start = time.perf_counter()
    result = answer_from_evidence(case["question"], hits, model)
    seconds = time.perf_counter() - start
    sources = {item["source"] for item in result["citations"]}
    return {**{k: v for k, v in case.items() if k != "hits"}, **result, "seconds": seconds,
            "exact_sources": result["status"] == "answered" and bool(sources)
            and sources == set(case["relevant_ids"])}


def summarize(rows):
    positive = [row for row in rows if row["relevant_ids"]]
    negative = [row for row in rows if not row["relevant_ids"]]
    times = sorted(row["seconds"] for row in rows)
    return {
        "answerable": len(positive),
        "answered": sum(row["status"] == "answered" for row in positive),
        "exact_sources": sum(row["exact_sources"] for row in positive),
        "unanswerable": len(negative),
        "refused": sum(row["status"] in ("abstained", "rejected") for row in negative),
        "false_answers": sum(row["status"] == "answered" for row in negative),
        "unverified": sum(row["status"] == "unverified" for row in rows),
        "mean_s": statistics.mean(times), "median_s": statistics.median(times),
        "p95_s": times[math.ceil(0.95 * len(times)) - 1],
    }


def run(size, path, payload):
    cases = json.loads(payload)
    model = ChatModel(path)
    measure(cases[0], model)  # Warm up once before timing either split.
    rows = [measure(case, model) for case in cases]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {"size": size, "revision": REVISIONS[size], "quantization": "Q4_K_M",
              "input_sha256": hashlib.sha256(payload).hexdigest(),
              "peak_rss_mib": peak / (1024 ** 2 if sys.platform == "darwin" else 1024),
              "overall": summarize(rows)}
    for split in ("development", "held-out"):
        report[split] = summarize([row for row in rows if row["split"] == split])
    print("RESULT", json.dumps(report), flush=True)
    for row in rows:
        print("CASE", size, json.dumps(row))
    directory = Path(".rag-cache")
    directory.mkdir(exist_ok=True)
    (directory / f"qwen-{size}.json").write_text(json.dumps({**report, "queries": rows}, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        data = json.dumps(prepare(), sort_keys=True).encode()
        for name in REVISIONS:
            subprocess.run([sys.executable, __file__, name, download(name)], input=data, check=True)
    else:
        run(sys.argv[1], sys.argv[2], sys.stdin.buffer.read())
