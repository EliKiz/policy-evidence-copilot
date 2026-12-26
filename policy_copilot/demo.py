"""Exercise local ingestion, retrieval, reranking and cited answers on synthetic files."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from policy_copilot.ingest import ingest
from policy_copilot.model_answers import NO_ANSWER, PolicyQA

# A small set of files keeps the demo quick.
DATA = Path(__file__).resolve().parents[1] / "data" / "retrieval_v1"


def verify_answer(result, source_file):
    source = f"{source_file.name}#L1-C0"
    text = source_file.read_text(encoding="utf-8")
    if result["status"] != "answered" or source not in result["reranked_top_five"]:
        raise SystemExit("Expected an answer from the temporary card lock policy.")
    if result["citations"] != [{"source": source, "quote": text}]:
        raise SystemExit("The citation must match the original card lock document.")
    answer = result["answer"]
    if f"[{source}]" not in answer or "locked in the mobile app" not in answer or "Unlocking restores" not in answer:
        raise SystemExit("Expected cited instructions for locking and unlocking the card.")


def run_demo():
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    labels = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    questions = {row["id"]: row for row in labels["queries"]}
    with TemporaryDirectory() as directory:
        root = Path(directory)
        files = {}
        for index, passage in enumerate(corpus["passages"], 1):
            path = root / f"policy-{index:02}.txt"
            path.write_text(passage["text"], encoding="utf-8")
            files[passage["id"]] = path

        output = root / "corpus.json"
        ingest(files.values(), output)
        passages = json.loads(output.read_text(encoding="utf-8"))["passages"]
        qa = PolicyQA(passages, cache_path=root / "embeddings.json")
        for key in ("q04", "q17"):
            case = questions[key]
            result = qa.answer(case["question"], include_rankings=True)
            print(json.dumps({"id": key, "question": case["question"], **result}, indent=2), flush=True)
            if key == "q04":
                verify_answer(result, files[case["relevant_ids"][0]])
            elif (result["status"] not in {"abstained", "rejected"}
                  or result["citations"] or result["answer"] != NO_ANSWER):
                raise SystemExit("Expected an explicit refusal without citations for the missing fee.")


if __name__ == "__main__":
    run_demo()
