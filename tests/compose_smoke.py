"""Exercise the running Compose service over HTTP using synthetic data."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


URL = "http://127.0.0.1:8000"
DATA = Path(__file__).resolve().parents[1] / "data" / "retrieval_v2"


def ask(question, headers={}):
    request = Request(
        URL + "/v1/answers",
        data=json.dumps({"question": question}).encode(),
        headers={"Content-Type": "application/json", **headers},
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


def check_access():
    """The same question with and without the key of the role that may read the rule."""
    source = "riverglass/fee-waivers/v1#1"
    question = "How much can a branch manager waive in fees for one member per calendar year?"
    keys = dict(entry.split("=", 1) for entry in os.environ["POLICY_ROLE_KEYS"].split(","))
    for role, allowed in ((None, False), ("compliance", False), ("branch-manager", True)):
        headers = {"Authorization": f"Bearer {keys[role]}"} if role else {}
        with urlopen(Request(URL + "/api/library", headers=headers), timeout=10) as response:
            names = {row["name"] for row in json.load(response)["documents"]}
        result = ask(question, headers)
        cited = source in {citation["source"] for citation in result["citations"]}
        if (source.split("#")[0] in names) != allowed or cited != allowed or ("waive up to 100 dollars" in result["answer"]) != allowed:
            raise SystemExit(f"Wrong access to {source} for {role}: {result['status']}")
        print(f"Verified access to {source} for {role or 'everyone'}")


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
        check_access()

    result = ask(question)
    if result["status"] != "answered" or not result["citations"]:
        raise SystemExit(f"Expected an answer from {sorted(sources)}")
    for citation in result["citations"]:
        source = citation["source"]
        if source not in sources or f"[{source}]" not in result["answer"] or citation["quote"] != text:
            raise SystemExit(f"Expected only the original text of {sorted(sources)}")
        print(f"Verified cited answer and exact quote from {source}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Check the usage guide library example")
    check(parser.parse_args().local)
