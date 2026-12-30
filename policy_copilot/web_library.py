"""Single-user document library for the local web interface."""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import quote, unquote
from unicodedata import normalize
from uuid import uuid4

from policy_copilot.access import EVERYONE, allowed_roles, visible
from policy_copilot.ingest import chunks

MAX_FILES = 10
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_BODY_BYTES = MAX_FILES * MAX_FILE_BYTES + 64 * 1024
MAX_PASSAGES = 2000


def log_failure(logger, event, error):
    """Log where a failure happened. Messages are omitted because they can quote documents."""
    kinds = []
    cause = error
    while cause is not None and len(kinds) < 5:
        kinds.append(type(cause).__name__)
        origin, cause = cause, cause.__cause__
    frame = origin.__traceback__
    while frame is not None and frame.tb_next is not None:
        frame = frame.tb_next
    location = (f"{Path(frame.tb_frame.f_code.co_filename).name}:{frame.tb_lineno}"
                if frame is not None else "unknown")
    logger.error("%s: %s at %s", event, " from ".join(kinds), location)


@dataclass(frozen=True)
class Library:
    qa: object
    documents: list
    revision: str
    demo: bool

    def describe(self, role=None):
        """List only the documents this role may see. Even a name can say too much."""
        visible_docs = {}
        for document in self.documents:
            if visible(document.get("allowed_roles", (EVERYONE,)), role):
                name = document["name"]
                result = visible_docs.setdefault(name, {"name": name, "chunks": 0})
                result["chunks"] += document["chunks"]
                if pages := document.get("skipped_pages"):
                    result["skipped_pages"] = sorted(set(result.get("skipped_pages", [])) | set(pages))
        return {"documents": list(visible_docs.values()), "revision": self.revision, "demo": self.demo}


def snapshot_path():
    if os.environ.get("POLICY_SAVE_LIBRARY") != "1":
        return None
    path = Path(".rag-cache/workspace-v1.json")
    configured = os.environ.get("POLICY_CORPUS")
    if configured and Path(configured).resolve() == path.resolve():
        raise ValueError("Use a separate startup corpus and workspace snapshot")
    return path


def save_snapshot(path, passages, can_commit=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"version": 1, "passages": passages}, stream)
        if can_commit is not None and not can_commit():
            return False
        temporary.replace(path)
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def restore_passages(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Unsupported workspace snapshot")
    passages = data.get("passages")
    if not isinstance(passages, list) or not 1 <= len(passages) <= MAX_PASSAGES:
        raise ValueError("Invalid workspace snapshot size")
    seen = set()
    for row in passages:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip()
            for field in ("id", "text")
        ) or row["id"] in seen:
            raise ValueError("Invalid workspace passage")
        seen.add(row["id"])
    return passages


def initial_library(qa, passages, demo):
    path = snapshot_path()
    if path is not None and path.exists():
        passages = restore_passages(path)
        qa = qa.with_passages(passages)
        demo = False
    return Library(qa, describe_passages(passages), uuid4().hex, demo)


def validate_names(files):
    if not 1 <= len(files) <= MAX_FILES:
        raise ValueError(f"Upload between 1 and {MAX_FILES} files")
    seen = set()
    for name, data in files:
        if (not name or len(name) > 160 or name.startswith(".")
                or any(c in name for c in "/\\:\x00")
                or any(ord(c) < 32 or ord(c) == 127 for c in name)
                or Path(name).suffix.lower() not in {".pdf", ".md", ".txt"}):
            raise ValueError("Use safe .pdf, .md or .txt filenames")
        # macOS filesystems can treat canonically equivalent names as identical.
        key = normalize("NFC", normalize("NFC", name).casefold())
        if key in seen:
            raise ValueError("Duplicate filenames are not allowed")
        seen.add(key)
        if not data:
            raise ValueError("Empty files are not allowed")
        if len(data) > MAX_FILE_BYTES:
            raise ValueError("Each file must be at most 5 MiB")


@contextmanager
def quiet_pdf_logs():
    """Discard parser diagnostics only while processing an uploaded PDF."""
    logger = logging.getLogger("pypdf")
    handlers, propagate = logger.handlers[:], logger.propagate
    logger.handlers = [logging.NullHandler()]
    logger.propagate = False
    try:
        yield
    finally:
        logger.handlers = handlers
        logger.propagate = propagate


def upload_sections(path, skipped_pages):
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as error:
            raise ValueError("PDF support is unavailable") from error
        # The CLI retains its normal diagnostics. Uploaded names and content never
        # enter diagnostic output from the web parser.
        with quiet_pdf_logs(), path.open("rb") as stream:
            try:
                reader = PdfReader(stream)
                if reader.is_encrypted:
                    raise ValueError("Encrypted PDF")
                found_text = False
                for number, page in enumerate(reader.pages, 1):
                    text = page.extract_text()
                    if "\x00" in text:
                        raise ValueError("Invalid PDF text")
                    if text.strip():
                        found_text = True
                        yield f"P{number}-", text
                    else:
                        skipped_pages.append(number)
                if not found_text:
                    raise ValueError("No extractable PDF text")
            except Exception as error:
                raise ValueError("Invalid PDF") from error
        return
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip() or "\x00" in text:
        raise ValueError("Invalid text")
    yield "", text


def parse_uploads(files):
    """Parse validated uploads using generated temporary filenames."""
    validate_names(files)
    passages = []
    with TemporaryDirectory(prefix="policy-upload-") as directory:
        for number, (name, data) in enumerate(files):
            path = Path(directory) / (str(number) + Path(name).suffix.lower())
            path.write_bytes(data)
            first = len(passages)
            skipped_pages = []
            for location, text in upload_sections(path, skipped_pages):
                for line, offset, excerpt in chunks(text):
                    if len(passages) >= MAX_PASSAGES:
                        raise ValueError("Too many passages")
                    source = f"{quote(name)}#{location}L{line}-C{offset}"
                    passages.append({"id": source, "text": excerpt})
            if first == len(passages):
                raise ValueError("No extractable text")
            if skipped_pages:
                # Store metadata once per file. Workers and snapshots carry these rows.
                passages[first]["skipped_pages"] = skipped_pages
    if not passages:
        raise ValueError("No extractable text")
    return passages


def describe_passages(passages):
    documents = {}
    for row in passages:
        name = unquote(row["id"].split("#", 1)[0])
        roles = allowed_roles(row)
        document = documents.setdefault((name, roles), {"name": name, "allowed_roles": roles, "chunks": 0})
        document["chunks"] += 1
        if "skipped_pages" in row:
            pages = row["skipped_pages"]
            if (not name.lower().endswith(".pdf") or not isinstance(pages, list)
                    or any(type(page) is not int or page < 1 for page in pages)
                    or pages != sorted(set(pages)) or "skipped_pages" in document):
                raise ValueError("Invalid skipped PDF pages")
            document["skipped_pages"] = pages
    return list(documents.values())


def make_library(qa, passages, names, vectors=None):
    documents = describe_passages(passages)
    # A worker can return files in a different order than the upload.
    documents.sort(key=lambda doc: names.index(doc["name"]))
    indexed = (qa.with_passages(passages) if vectors is None
               else qa.with_vectors(passages, vectors))
    return Library(indexed, documents, uuid4().hex, False)


def persist_library(passages, can_commit=None):
    """Check a queued job immediately before the atomic commit, after serialization."""
    snapshot = snapshot_path()
    if snapshot is not None:
        try:
            return save_snapshot(snapshot, passages, can_commit)
        except OSError as error:
            raise RuntimeError("Unable to save workspace snapshot") from error
    return can_commit is None or can_commit()


def build_library(qa, files):
    """Parse and index a candidate before publishing it to the active library."""
    passages = parse_uploads(files)
    candidate = make_library(qa, passages, [name for name, _ in files])
    persist_library(passages)
    return candidate
