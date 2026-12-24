from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from policy_copilot.lexical import Retriever
from policy_copilot.ingest import MAX_CHARS, build_corpus, ingest
from policy_copilot.model_answers import answer_from_evidence


def write_pdf(path, texts, *, encrypted=False):
    """Create synthetic single-line pages and image-only pages in memory."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for text in texts:
        page = writer.add_blank_page(width=6000, height=300)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        if text is None:
            stream.set_data(b"q 20 0 0 20 0 0 cm BI /W 1 /H 1 /BPC 8 /CS /G ID \x80 EI Q")
        else:
            stream.set_data(f"BT /F1 10 Tf 30 100 Td ({text}) Tj ET".encode("ascii"))
        page.replace_contents(stream)
    if encrypted:
        writer.encrypt("test-only")
    writer.write(str(path))


class OptionalReaderTests(unittest.TestCase):
    def test_missing_pdf_dependency_is_actionable(self):
        with TemporaryDirectory() as directory, patch.dict("sys.modules", {"pypdf": None}):
            path = Path(directory) / "guide.pdf"
            path.touch()
            with self.assertRaisesRegex(ValueError, "requirements/pdf.txt"):
                build_corpus([path])


@unittest.skipUnless(find_spec("pypdf"), "Install requirements/pdf.txt for PDF integration tests")
class PDFIngestionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.pdf = self.root / "Desk guide.PDF"
        self.output = self.root / "corpus.json"

    def test_page_numbers_survive_mixed_ingestion_retrieval_and_citation(self):
        notes = self.root / "notes.md"
        notes.write_text("Parking is free.", encoding="utf-8")
        write_pdf(self.pdf, ["Lobby hours.", None, "The library opens at noon."])
        warnings = StringIO()
        with redirect_stderr(warnings):
            self.assertEqual(ingest([notes, self.pdf], self.output), 3)
        self.assertIn("without extractable text: 2", warnings.getvalue())
        passages = json.loads(self.output.read_text(encoding="utf-8"))["passages"]
        self.assertEqual([p["id"] for p in passages], [
            "Desk%20guide.PDF#P1-L1-C0", "Desk%20guide.PDF#P3-L1-C0", "notes.md#L1-C0",
        ])
        hits = Retriever(passages).search("library")
        model = Mock()
        model.complete.side_effect = ["[1]", "YES"]
        answer = answer_from_evidence("When does the library open?", hits, model)
        self.assertEqual(answer["answer"], "The library opens at noon. [Desk%20guide.PDF#P3-L1-C0]")

    def test_long_pages_restart_offsets_and_keep_distinct_ids(self):
        write_pdf(self.pdf, ["A" * (MAX_CHARS + 10), "B"])
        passages = build_corpus([self.pdf])["passages"]
        self.assertEqual([p["text"] for p in passages], ["A" * MAX_CHARS, "A" * 10, "B"])
        self.assertEqual(passages[1]["id"], f"Desk%20guide.PDF#P1-L1-C{MAX_CHARS}")
        self.assertEqual(passages[2]["id"], "Desk%20guide.PDF#P2-L1-C0")

    def test_unreadable_pdf_preserves_existing_corpus(self):
        self.output.write_bytes(b"previous corpus")
        write_pdf(self.pdf, [None])
        with self.assertRaisesRegex(ValueError, "OCR"):
            ingest([self.pdf], self.output)
        write_pdf(self.pdf, ["Access restricted."], encrypted=True)
        with self.assertRaisesRegex(ValueError, "encrypted"):
            ingest([self.pdf], self.output)
        self.pdf.write_bytes(b"%PDF-1.4\ntruncated")
        with self.assertRaisesRegex(ValueError, "Cannot read PDF"):
            ingest([self.pdf], self.output)
        self.assertEqual(self.output.read_bytes(), b"previous corpus")
