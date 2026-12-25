"""Build a local passage corpus from PDF, UTF-8 text and Markdown files."""

import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


OUTPUT = Path(".rag-cache/local-corpus.json")
MAX_CHARS = 600


SENTENCE_END = re.compile(r"""[.!?]["')\]\u00bb\u201d\u2019]*(?=\s)""")
MARKER_PART = r"(?:\d+(?:\.\d+)*|[a-z]|[ivxlc]{2,})\."
LIST_MARKER = re.compile(
    rf"\s*(?:[-*+>]\s+)*(?:(?:section|article|clause|rule)\s+)?{MARKER_PART}", re.I)
NESTED_MARKER = re.compile(rf"\s+{MARKER_PART}", re.I)


def sentence_ends(text, start, limit):
    """Check each marker once, including nested prefixes such as '2. a.'."""
    previous = start
    marker = LIST_MARKER
    for match in SENTENCE_END.finditer(text, start, limit + 1):
        if match.end() > limit:
            break
        newline = text.rfind("\n", previous, match.end())
        if newline >= 0:
            previous = newline + 1
            marker = LIST_MARKER
        if marker is not None and marker.fullmatch(text, previous, match.end()):
            marker = NESTED_MARKER
        else:
            marker = None
            yield match.end()
        previous = match.end()


def evidence_sentences(text):
    """Keep clause labels and internal whitespace in verbatim excerpts."""
    start = 0
    for end in sentence_ends(text, 0, len(text)):
        yield text[start:end].strip()
        start = end
    tail = text[start:].strip()
    if tail:
        yield tail


def split_point(text, start, limit):
    """Find the last natural boundary in text[start:limit], or limit if there is none."""
    paragraph = text.rfind("\n\n", start + 1, limit + 2)
    if paragraph != -1:
        return paragraph
    sentence = max(sentence_ends(text, start, limit), default=None)
    if sentence is not None:
        return sentence
    line = text.rfind("\n", start + 1, limit + 1)
    if line != -1:
        return line
    for position in range(limit, start, -1):
        if text[position].isspace():
            return position
    return limit


def chunks(text):
    """Prefer complete paragraphs, then sentences, lines and words within the character budget."""
    start = 0
    line = 1
    while start < len(text):
        while start < len(text) and text[start].isspace():
            line += text[start] == "\n"
            start += 1
        if start == len(text):
            break
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            end = split_point(text, start, end)
        excerpt = text[start:end].rstrip()
        yield line, start, excerpt
        line += text.count("\n", start, end)
        start = end


def pdf_pages(path):
    """Keep original page numbers even when some pages have no text layer."""
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise ValueError("PDF input requires python -m pip install -r requirements/pdf.txt") from error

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
