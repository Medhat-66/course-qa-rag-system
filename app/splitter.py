"""
splitter.py
===========

Turns loaded ``RawDocument`` segments into embedding-ready chunks with
rich metadata (course, filename, page, doc type, chunk id).

Uses LangChain's ``RecursiveCharacterTextSplitter`` so chunk boundaries
prefer natural text breaks (paragraphs -> sentences -> words) rather than
hard character cuts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LCDocument

from app.loader import RawDocument
from app.utils import get_logger

logger = get_logger(__name__)


@dataclass
class ChunkingConfig:
    chunk_size: int = 800
    chunk_overlap: int = 150


def _make_chunk_id(course: str, filename: str, page: int, index: int) -> str:
    """Deterministic, short, human-traceable chunk id."""
    raw = f"{course}::{filename}::p{page}::c{index}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{digest}"


def split_documents(
    raw_documents: List[RawDocument],
    config: ChunkingConfig | None = None,
) -> List[LCDocument]:
    """
    Chunk raw documents into LangChain ``Document`` objects ready for
    embedding, each carrying full provenance metadata.

    Parameters
    ----------
    raw_documents:
        Output of :func:`app.loader.load_documents`.
    config:
        Chunking parameters. Defaults to chunk_size=800, chunk_overlap=150
        per project spec.
    """
    config = config or ChunkingConfig()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: List[LCDocument] = []

    for raw_doc in raw_documents:
        if not raw_doc.text.strip():
            continue

        pieces = splitter.split_text(raw_doc.text)
        for idx, piece in enumerate(pieces):
            chunk_id = _make_chunk_id(raw_doc.course, raw_doc.filename, raw_doc.page, idx)
            metadata = {
                "course": raw_doc.course,
                "filename": raw_doc.filename,
                "doc_type": raw_doc.doc_type,
                "page": raw_doc.page,
                "chunk_id": chunk_id,
                "chunk_index": idx,
                **raw_doc.extra_metadata,
            }
            chunks.append(LCDocument(page_content=piece, metadata=metadata))

    logger.info(
        "Split %d source segment(s) into %d chunk(s) (chunk_size=%d, overlap=%d).",
        len(raw_documents),
        len(chunks),
        config.chunk_size,
        config.chunk_overlap,
    )
    return chunks