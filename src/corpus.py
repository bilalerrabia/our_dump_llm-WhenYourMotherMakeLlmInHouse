"""Corpus ingestion: turn a file or a directory of documents into one text.

Supported inputs (add a suffix to ``EXTRACTORS`` to support more):

- plain text: ``.txt .text .md .markdown .rst`` — read as UTF-8, byte-exact
- ``.pdf``   — pypdf, one chunk per page
- ``.docx``  — python-docx, paragraphs then table cells
- ``.epub``  — ebooklib + lxml, one chunk per XHTML document

Directories are walked sorted and every supported file is included, so the
concatenation order (and therefore the corpus hash that keys the tokenizer
cache) is reproducible. Files whose suffix has no extractor, files that fail to
decode or parse, and documents with no extractable text are skipped with a
printed reason instead of aborting the run.

Plain text is appended verbatim; text pulled out of PDF/DOCX/EPUB is lightly
cleaned (CRLF -> LF, NUL bytes dropped, trailing spaces and 3+ newlines
collapsed) because those extractors emit layout-driven whitespace.

Chunks are joined with a blank line, so the tokenizer never merges tokens
across a document boundary.

CLI: ``uv run python -m src.corpus data`` prints a per-file character report.
"""

from __future__ import annotations

import os
import re

TEXT_SUFFIXES = (".txt", ".text", ".md", ".markdown", ".rst")
PDF_SUFFIXES = (".pdf",)
DOCX_SUFFIXES = (".docx",)
EPUB_SUFFIXES = (".epub",)
SUPPORTED_SUFFIXES = TEXT_SUFFIXES + PDF_SUFFIXES + DOCX_SUFFIXES + EPUB_SUFFIXES

_TRIM_LINE_ENDS = re.compile(r"[ \t]+\n")
_COLLAPSE_BLANKS = re.compile(r"\n{3,}")


class UnsupportedDocument(Exception):
    """The path has no extractor (or cannot be read by the one it has)."""


def suffix_of(path: str) -> str:
    return os.path.splitext(path)[1].lower()


def is_supported(path: str) -> bool:
    return suffix_of(path) in SUPPORTED_SUFFIXES


def _clean_extracted(text: str) -> str:
    """Normalize whitespace introduced by PDF/DOCX/EPUB extraction."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _TRIM_LINE_ENDS.sub("\n", text)
    text = _COLLAPSE_BLANKS.sub("\n\n", text)
    return text.strip()


def _extract_plain(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _extract_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # pragma: no cover - depends on the encryption
            raise UnsupportedDocument(f"encrypted PDF ({exc})") from exc
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_docx(path: str) -> str:
    import docx

    document = docx.Document(path)
    parts = [paragraph.text for paragraph in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            parts.append("\t".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_epub(path: str) -> str:
    import ebooklib
    from ebooklib import epub
    from lxml import html as lxml_html

    book = epub.read_epub(path)
    parts: list[str] = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        tree = lxml_html.fromstring(item.get_content())
        parts.append(tree.text_content())
    return "\n\n".join(parts)


EXTRACTORS = {
    **{suffix: _extract_plain for suffix in TEXT_SUFFIXES},
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".epub": _extract_epub,
}
_CLEANING_EXTRACTORS = {_extract_pdf, _extract_docx, _extract_epub}


def extract_text(path: str) -> str:
    """Return the text of one document, raising ``UnsupportedDocument``."""
    extractor = EXTRACTORS.get(suffix_of(path))
    if extractor is None:
        raise UnsupportedDocument(
            f"unsupported format {suffix_of(path) or '(none)'}"
            f" (supported: {' '.join(SUPPORTED_SUFFIXES)})"
        )
    text = extractor(path)
    return _clean_extracted(text) if extractor in _CLEANING_EXTRACTORS else text


def find_corpus_files(path: str) -> list[str]:
    """Return supported documents under ``path``, sorted; a file returns itself."""
    if not os.path.isdir(path):
        return [path]
    return sorted(
        os.path.join(root, name)
        for root, _, names in os.walk(path)
        for name in names
        if is_supported(name)
    )


def load_corpus(
    path: str, max_chars: int | None = None, *, verbose: bool = True
) -> str:
    """Read and concatenate the corpus from a document or a directory.

    Exits with a message when nothing usable is found. ``max_chars`` truncates
    the joined text (it is part of the cache tag via the caller's hash).
    """
    files = find_corpus_files(path)
    if not files:
        raise SystemExit(
            f"no supported documents found in {path}"
            f" (supported: {' '.join(SUPPORTED_SUFFIXES)})"
        )

    chunks: list[str] = []
    failures: list[str] = []
    for file in files:
        try:
            chunk = extract_text(file)
        except UnsupportedDocument as exc:
            failures.append(f"{os.path.basename(file)}: {exc}")
            if verbose:
                print(f"[data] skipping {file}: {exc}")
            continue
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            failures.append(f"{os.path.basename(file)}: {type(exc).__name__}: {exc}")
            if verbose:
                print(f"[data] skipping {file}: {type(exc).__name__}: {exc}")
            continue
        except Exception as exc:  # malformed PDF/DOCX/EPUB from third-party libs
            failures.append(f"{os.path.basename(file)}: {type(exc).__name__}: {exc}")
            if verbose:
                print(f"[data] skipping {file}: {type(exc).__name__}: {exc}")
            continue

        if not chunk.strip():
            failures.append(f"{os.path.basename(file)}: no extractable text")
            if verbose:
                print(f"[data] skipping {file}: no extractable text")
            continue

        chunks.append(chunk)
        if verbose:
            print(f"[data] loaded {file}: {len(chunk)} characters")

    if not chunks:
        detail = f" ({failures[-1]})" if failures else ""
        raise SystemExit(f"no text found in {path}{detail}")

    text = "\n\n".join(chunks)
    if max_chars is not None:
        text = text[:max_chars]
    if not text:
        raise SystemExit(f"no text found in {path}")
    return text


def main(argv: list[str] | None = None) -> None:
    import sys

    args = sys.argv[1:] if argv is None else argv
    path = args[0] if args else "data"

    files = find_corpus_files(path)
    if not files:
        raise SystemExit(f"no supported documents found in {path}")

    seen = 0
    for file in files:
        try:
            chunk = extract_text(file)
        except Exception as exc:
            print(f"{'skip':>10}  {file}  ({type(exc).__name__}: {exc})")
            continue
        seen += 1
        print(f"{len(chunk):>10}  {file}")

    text = load_corpus(path, verbose=False)
    print(f"\n{seen} documents, {len(text):,} characters total")


if __name__ == "__main__":
    main()