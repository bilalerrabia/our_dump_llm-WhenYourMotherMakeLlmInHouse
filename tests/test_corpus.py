"""Corpus ingestion tests: every supported format, plus skip/ordering rules.

Fixtures are generated at test time (no binary blobs in the repo): a minimal
single-page PDF, a DOCX with a table, and an EPUB with one chapter.
"""

import subprocess
import sys

import pytest

from src.corpus import (
    SUPPORTED_SUFFIXES,
    UnsupportedDocument,
    extract_text,
    find_corpus_files,
    is_supported,
    load_corpus,
)
from src.train import load_text


def write_pdf(path, lines: list[str]) -> None:
    """Write a minimal valid one-page PDF with a Helvetica text layer."""
    content = (
        "BT /F1 12 Tf 72 720 Td 14 TL "
        + " ".join(f"({line}) Tj T*" for line in lines)
        + " ET"
    ).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(content), content),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 %d\n" % (len(objects) + 1)
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref_at,
    )
    path.write_bytes(bytes(out))


def write_docx(path) -> None:
    import docx

    document = docx.Document()
    document.add_heading("Scaling notes", level=1)
    document.add_paragraph("The corpus is the bottleneck, not the config.")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "rung"
    table.cell(0, 1).text = "123M"
    document.save(str(path))


def write_epub(path) -> None:
    import ebooklib
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("corpus-test-1")
    book.set_title("Corpus Test")
    book.set_language("en")

    chapter = epub.EpubHtml(title="Chapter 1", file_name="ch1.xhtml", lang="en")
    chapter.content = (
        "<html><head><title>c</title></head><body><h1>Chapter One</h1>"
        "<p>The quick brown fox jumps over the lazy dog.</p></body></html>"
    )
    book.add_item(chapter)
    book.toc = (chapter,)
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    book.spine = ["nav", chapter]
    epub.write_epub(str(path), book, {})


def test_supported_suffixes_cover_the_todo_formats():
    assert {".txt", ".md", ".pdf", ".docx", ".epub"} <= set(SUPPORTED_SUFFIXES)
    assert is_supported("paper.PDF") and not is_supported("weights.bin")


def test_plain_text_is_read_without_rewriting_content(tmp_path):
    # Text-mode reading uses universal newlines: \r\n becomes \n, nothing else changes.
    path = tmp_path / "a.txt"
    path.write_text("line one\r\nline two\r\n", encoding="utf-8")
    assert extract_text(str(path)) == "line one\nline two\n"


def test_extract_pdf_text_layer(tmp_path):
    path = tmp_path / "paper.pdf"
    write_pdf(path, ["Transformers are all you need", "Second line of the page"])

    text = extract_text(str(path))
    assert "Transformers are all you need" in text
    assert "Second line of the page" in text
    assert "\r" not in text


def test_extract_docx_paragraphs_and_tables(tmp_path):
    path = tmp_path / "notes.docx"
    write_docx(path)

    text = extract_text(str(path))
    assert "Scaling notes" in text
    assert "corpus is the bottleneck" in text
    assert "rung" in text and "123M" in text


def test_extract_epub_chapter_text(tmp_path):
    path = tmp_path / "book.epub"
    write_epub(path)

    text = extract_text(str(path))
    assert "Chapter One" in text
    assert "quick brown fox" in text
    assert "<p>" not in text and "<html" not in text


def test_unsupported_format_raises(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"\x00\x01\x02")
    with pytest.raises(UnsupportedDocument, match="unsupported format"):
        extract_text(str(path))


def test_directory_is_sorted_and_skips_unknown_and_empty(tmp_path):
    (tmp_path / "b.md").write_text("beta", encoding="utf-8")
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "notes.xyz").write_text("ignored", encoding="utf-8")

    assert [name.rsplit("/", 1)[-1] for name in find_corpus_files(str(tmp_path))] == [
        "a.txt",
        "b.md",
        "empty.txt",
    ]
    assert load_corpus(str(tmp_path), verbose=False) == "alpha\n\nbeta"


def test_mixed_formats_join_in_path_order(tmp_path):
    (tmp_path / "01.txt").write_text("plain text first", encoding="utf-8")
    (tmp_path / "02.pdf").parent.mkdir(exist_ok=True)
    write_pdf(tmp_path / "02.pdf", ["pdf comes second"])
    (tmp_path / "03.docx").parent.mkdir(exist_ok=True)
    write_docx(tmp_path / "03.docx")

    text = load_corpus(str(tmp_path), verbose=False)
    assert text.index("plain text first") < text.index("pdf comes second")
    assert text.index("pdf comes second") < text.index("Scaling notes")
    assert "\n\n" in text


def test_max_chars_truncates_joined_text(tmp_path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    assert load_corpus(str(tmp_path), max_chars=7, verbose=False) == "alpha\n\n"


def test_directory_with_only_unknown_files_raises(tmp_path):
    (tmp_path / "weights.bin").write_bytes(b"\x00\x01")
    with pytest.raises(SystemExit, match="no supported documents found"):
        load_corpus(str(tmp_path), verbose=False)


def test_unreadable_supported_file_reports_the_reason(tmp_path):
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf at all")
    with pytest.raises(SystemExit, match=r"no text found.*bad\.pdf"):
        load_corpus(str(tmp_path), verbose=False)


def test_single_pdf_as_data_path(tmp_path):
    path = tmp_path / "solo.pdf"
    write_pdf(path, ["Solo document body"])
    assert "Solo document body" in load_corpus(str(path), verbose=False)


def test_train_load_text_uses_the_corpus_adapter(tmp_path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    write_pdf(tmp_path / "b.pdf", ["pdf body"])

    text = load_text(str(tmp_path))
    assert text.startswith("alpha\n\n")
    assert "pdf body" in text


def test_module_cli_reports_documents(tmp_path):
    (tmp_path / "a.md").write_text("# Title\n\nBody text", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "src.corpus", str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "1 documents" in result.stdout
    assert "characters total" in result.stdout