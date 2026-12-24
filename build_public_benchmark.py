"""Build the Doc2Dial retrieval benchmark from the original dataset archive."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from ingest import chunks


SELECTION = Path(__file__).resolve().parent / "data" / "doc2dial_v1" / "selection.json"
OUTPUT = Path(".rag-cache/doc2dial_v1")
VERSION = "doc2dial-retrieval-v1"
ARCHIVE_SHA256 = "94499fa5259f69018d2458cb948552e7a05f424711a95a562bb9e816a515dc23"
MIN_COPY = 40  # Shorter answers are too generic to treat a textual match as a copy.


def page_name(doc_id):
    """Drop the part number, so that all parts of a web page stay together."""
    return re.sub(r"#\d+(_\d+)?$", "", doc_id)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.lower()))


def split_documents(documents):
    """Chunk each document with the application's own ingestion code."""
    passages = {}
    names = set()
    for doc_id, document in documents.items():
        name = re.sub(r"[^a-z0-9]+", "-", doc_id.lower()).strip("-")
        if name in names:
            raise ValueError(f"Ambiguous document name: {name}")
        names.add(name)
        passages[doc_id] = [
            (f"{document['domain']}/{name}#L{line}-C{offset}", offset, text)
            for line, offset, text in chunks(document["doc_text"])
        ]
    return passages


def relevant_passages(document, own, everything, references):
    """Find chunks holding an annotated answer span, including copies on other pages."""
    relevant = set()
    for reference in references:
        span = document["spans"][reference]
        start, end = span["start_sp"], span["end_sp"]
        for source, offset, text in own:
            shared = min(end, offset + len(text)) - max(start, offset)
            if shared * 2 >= end - start:
                relevant.add(source)
        answer = normalize(span["text_sp"])
        if len(answer) >= MIN_COPY:
            relevant.update(source for source, text in everything if answer in text)
    return sorted(relevant)


def build(documents, dialogues, selection):
    excluded = set(selection["excluded_pages"])
    kept = {key: doc for key, doc in documents.items() if page_name(key) not in excluded}
    passages = split_documents(kept)
    everything = [(source, normalize(text)) for rows in passages.values() for source, _, text in rows]
    labels = {"development": [], "held-out": []}
    for item in selection["questions"]:
        dialogue = dialogues[item["dialogue"]]
        turns = {turn["turn_id"]: turn for turn in dialogue["turns"]}
        question, reply = turns[item["turn"]], turns[item["turn"] + 1]
        if (dialogue["doc_id"] in kept) != item["answerable"]:
            raise ValueError(f"Question {item} contradicts the excluded pages")
        relevant = []
        if item["answerable"]:
            relevant = relevant_passages(
                documents[dialogue["doc_id"]], passages[dialogue["doc_id"]], everything,
                [reference["sp_id"] for reference in reply["references"]],
            )
            if not relevant:
                raise ValueError(f"No passage contains the answer to {item}")
        labels[item["split"]].append({
            "id": f"{item['dialogue'][:12]}-{item['turn']}",
            "question": " ".join(question["utterance"].split()), "relevant_ids": relevant,
        })
    corpus = {"version": VERSION, "passages": [
        {"id": source, "text": text} for rows in passages.values() for source, _, text in rows
    ]}
    return corpus, {split: {"version": VERSION, "split": split, "queries": rows}
                    for split, rows in labels.items()}


def read_archive(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Expected the original doc2dial_v1.0.1.zip archive")
    documents, dialogues = {}, {}
    with ZipFile(path) as archive:
        for domain in json.loads(archive.read("doc2dial_doc.json"))["doc_data"].values():
            documents.update(domain)
        for split in ("train", "validation", "test"):
            for domain in json.loads(archive.read(f"doc2dial_dial_{split}.json"))["dial_data"].values():
                for rows in domain.values():
                    dialogues.update((row["dial_id"], row) for row in rows)
    return documents, dialogues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="path to doc2dial_v1.0.1.zip")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    corpus, labels = build(*read_archive(args.archive), selection)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("corpus.json", corpus), ("queries.json", labels["development"]),
                        ("held_out.json", labels["held-out"])):
        text = json.dumps(value, ensure_ascii=False, indent=1)
        (args.output / name).write_text(text + "\n", encoding="utf-8")
    print(f"Wrote {len(corpus['passages'])} passages")


if __name__ == "__main__":
    main()
