"""Exercise the running Compose service over HTTP using synthetic data."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


URL = "http://127.0.0.1:8000"
DATA = Path(__file__).resolve().parents[1] / "data" / "retrieval_v2"


def ask(question):
    request = Request(
        URL + "/v1/answers",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def check(local):
    with urlopen(URL + "/health", timeout=5) as response:
        if json.load(response) != {"status": "ready"}:
            raise SystemExit("Service is not ready")

    if local:
        question = "When does the library open on Sundays?"
        sources = {"library.txt#L1-C0"}
        text = "The library opens at noon on Sundays."
    else:
        labels = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
        cases = {row["id"]: row for row in labels["queries"]}
        question = cases["q04"]["question"]
        original, = cases["q04"]["relevant_ids"]
        corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
        text = next(row["text"] for row in corpus["passages"] if row["id"] == original)
        # A verbatim copy counts as the original.
        sources = {row["id"] for row in corpus["passages"] if row["text"] == text}
        refusal = ask(cases["q17"]["question"])
        if refusal["status"] not in {"abstained", "rejected"} or refusal["citations"]:
            raise SystemExit("Expected a refusal without citations for the missing fee")
        print("Verified the missing-fee refusal")

    result = ask(question)
    cited = [citation["source"] for citation in result["citations"]]
    if result["status"] != "answered" or len(cited) != 1 or not sources.issuperset(cited):
        raise SystemExit(f"Expected an answer from one of {sorted(sources)}")
    if f"[{cited[0]}]" not in result["answer"] or result["citations"][0]["quote"] != text:
        raise SystemExit(f"Expected the original source text from {cited[0]}")
    print(f"Verified cited answer and exact quote from {cited[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Check the usage guide library example")
    check(parser.parse_args().local)
