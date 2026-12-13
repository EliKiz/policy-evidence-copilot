"""Build a local passage corpus from PDF, UTF-8 text and Markdown files."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


OUTPUT = Path(".rag-cache/local-corpus.json")
MAX_CHARS = 600


def chunks(text):
    """Prefer complete paragraphs, then lines, then words within the character budget."""
    start = 0
    line = 1
    while start < len(text):
        while start < len(text) and text[start].isspace():
            line += text[start] == "\n"
            start += 1
        if start == len(text):
            break
        end = min(start + MAX_CHARS, len(text))
        if end < len(text) and not text[end].isspace():
            for separator in ("\n\n", "\n", " "):
                boundary = text.rfind(separator, start, end)
                if boundary > start:
                    end = boundary
                    break
        excerpt = text[start:end].rstrip()
        yield line, start, excerpt
        line += text.count("\n", start, end)
        start = end


def pdf_pages(path):
    """Keep original page numbers even when some pages have no text layer."""
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise ValueError("PDF input requires python -m pip install -r requirements-pdf.txt") from error

    skipped = []
    found_text = False
    with path.open("rb") as stream:
        try:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise ValueError("encrypted PDFs are unsupported")
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text()
                if not text.strip():
                    skipped.append(number)
                    continue
                if "\x00" in text:
                    raise ValueError(f"invalid extracted text on page {number}")
                found_text = True
                yield f"P{number}-", text
        except Exception as error:
            # Malformed PDF streams can raise native exceptions as well as parser errors.
            raise ValueError(f"Cannot read PDF {path.name}: {error}") from error
    if not found_text:
        raise ValueError(f"No extractable text in {path.name}. Run OCR on scanned pages first.")
    if skipped:
        pages = ", ".join(map(str, skipped))
        print(f"{path.name}: skipped pages without extractable text: {pages}", file=sys.stderr)


def sections(path):
    if path.suffix.lower() == ".pdf":
        yield from pdf_pages(path)
        return
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip() or "\x00" in text:
        raise ValueError(f"Expected nonempty text in {path.name}")
    yield "", text


def build_corpus(paths):
    passages = []
    names = set()
    for path in sorted(paths, key=lambda item: item.name):
        if path.suffix.lower() not in {".txt", ".md", ".pdf"} or not path.is_file():
            raise ValueError(f"Expected a .txt, .md or .pdf file: {path}")
        if path.name in names:
            raise ValueError(f"Duplicate filename: {path.name}. Give each input a unique name.")
        names.add(path.name)
        for location, text in sections(path):
            for line, offset, excerpt in chunks(text):
                source = f"{quote(path.name)}#{location}L{line}-C{offset}"
                passages.append({"id": source, "text": excerpt})
    return {"version": "local-text-v1", "passages": passages}


def ingest(paths, output=OUTPUT):
    corpus = build_corpus(paths)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(corpus, stream, ensure_ascii=False, indent=2)
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(corpus["passages"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        count = ingest(args.files)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {count} passages to {OUTPUT}")


if __name__ == "__main__":
    main()
