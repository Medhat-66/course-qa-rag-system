"""
loader.py
=========

Multi-format document loading for the RAG ingestion pipeline.

Supported formats: PDF, DOCX, TXT, CSV.

Design notes
------------
- Each format has a dedicated ``_load_*`` function returning a list of
  ``RawDocument`` (one per page for PDFs, one per file otherwise).
- ``load_documents`` walks a directory tree (one subdirectory per course)
  and dispatches by file extension, skipping empty/corrupt files with a
  warning rather than crashing the whole ingestion run.
- Encoding issues in TXT/CSV are handled defensively.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import fitz  # PyMuPDF
import pandas as pd
from docx import Document as DocxDocument

from app.utils import DocumentLoadError, clean_text, get_logger, is_probably_empty

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv"}


@dataclass
class RawDocument:
    """A single unit of extracted text prior to chunking."""

    text: str
    course: str
    filename: str
    doc_type: str
    page: int = 1
    extra_metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Per-format loaders
# --------------------------------------------------------------------------- #

def _load_pdf(path: Path, course: str) -> List[RawDocument]:
    docs: List[RawDocument] = []
    try:
        with fitz.open(path) as pdf:
            for page_index, page in enumerate(pdf, start=1):
                text = clean_text(page.get_text("text"))
                if is_probably_empty(text):
                    continue
                docs.append(
                    RawDocument(
                        text=text,
                        course=course,
                        filename=path.name,
                        doc_type="pdf",
                        page=page_index,
                    )
                )
    except Exception as exc:  # noqa: BLE001 - want to catch any PyMuPDF failure
        raise DocumentLoadError(f"Failed to parse PDF '{path.name}': {exc}") from exc
    return docs


def _load_docx(path: Path, course: str) -> List[RawDocument]:
    try:
        document = DocxDocument(str(path))
        paragraphs = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        # Also capture table content, which python-docx paragraphs skip.
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        text = clean_text("\n".join(paragraphs))
    except Exception as exc:  # noqa: BLE001
        raise DocumentLoadError(f"Failed to parse DOCX '{path.name}': {exc}") from exc

    if is_probably_empty(text):
        return []
    return [RawDocument(text=text, course=course, filename=path.name, doc_type="docx", page=1)]


def _read_text_with_fallback_encoding(path: Path) -> str:
    """Try utf-8 first, then fall back to a permissive latin-1 decode."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        logger.warning("UTF-8 decode failed for '%s' — retrying with latin-1.", path.name)
        return path.read_text(encoding="latin-1", errors="replace")


def _load_txt(path: Path, course: str) -> List[RawDocument]:
    try:
        raw = _read_text_with_fallback_encoding(path)
    except Exception as exc:  # noqa: BLE001
        raise DocumentLoadError(f"Failed to read TXT '{path.name}': {exc}") from exc

    text = clean_text(raw)
    if is_probably_empty(text):
        return []
    return [RawDocument(text=text, course=course, filename=path.name, doc_type="txt", page=1)]


def _load_csv(path: Path, course: str) -> List[RawDocument]:
    try:
        df = pd.read_csv(path, encoding="utf-8", engine="python", on_bad_lines="skip")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1", engine="python", on_bad_lines="skip")
    except (pd.errors.EmptyDataError, csv.Error) as exc:
        raise DocumentLoadError(f"Failed to parse CSV '{path.name}': {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise DocumentLoadError(f"Failed to parse CSV '{path.name}': {exc}") from exc

    if df.empty:
        return []

    # Render each row as "col: value" pairs so semantic meaning survives chunking.
    lines = []
    for row_index, row in df.iterrows():
        row_str = "; ".join(f"{col}: {val}" for col, val in row.items() if pd.notna(val))
        if row_str:
            lines.append(f"Row {row_index + 1} -> {row_str}")

    text = clean_text("\n".join(lines))
    if is_probably_empty(text):
        return []
    return [RawDocument(text=text, course=course, filename=path.name, doc_type="csv", page=1)]


_LOADER_DISPATCH = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".csv": _load_csv,
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def load_file(path: Path, course: str) -> List[RawDocument]:
    """Load a single file, dispatching on its extension. Never raises for unsupported types."""
    suffix = path.suffix.lower()
    loader_fn = _LOADER_DISPATCH.get(suffix)
    if loader_fn is None:
        logger.warning("Skipping unsupported file type: %s", path.name)
        return []

    try:
        docs = loader_fn(path, course)
        if not docs:
            logger.warning("No extractable text found in '%s' — skipping.", path.name)
        else:
            logger.info("Loaded %d segment(s) from '%s' (course=%s).", len(docs), path.name, course)
        return docs
    except DocumentLoadError as exc:
        logger.warning(str(exc))
        return []


def load_documents(data_dir: str) -> List[RawDocument]:
    """
    Walk ``data_dir``, treating each immediate subdirectory as a "course",
    and load every supported file within it.

    Directory layout expected::

        data/
          course_1/
            syllabus.pdf
            notes.docx
          course_2/
            slides.csv

    Files directly under ``data_dir`` (not inside a course folder) are
    assigned course="general".
    """
    root = Path(data_dir)
    if not root.exists():
        logger.warning("Data directory '%s' does not exist.", data_dir)
        return []

    all_docs: List[RawDocument] = []

    course_dirs = [d for d in root.iterdir() if d.is_dir()]
    loose_files = [f for f in root.iterdir() if f.is_file()]

    for loose_file in loose_files:
        all_docs.extend(load_file(loose_file, course="general"))

    for course_dir in course_dirs:
        course_name = course_dir.name
        files = sorted(p for p in course_dir.rglob("*") if p.is_file())
        if not files:
            logger.warning("Course directory '%s' has no files.", course_name)
            continue
        for file_path in files:
            all_docs.extend(load_file(file_path, course=course_name))

    logger.info("Total loaded segments across all courses: %d", len(all_docs))
    return all_docs
