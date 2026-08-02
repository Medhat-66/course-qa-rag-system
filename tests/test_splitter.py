"""Unit tests for app.splitter."""

from app.loader import RawDocument
from app.splitter import ChunkingConfig, split_documents


def _make_raw_doc(length: int) -> RawDocument:
    text = ("This is a sentence about the course topic. " * 50)[:length]
    return RawDocument(text=text, course="course_1", filename="notes.txt", doc_type="txt", page=1)


def test_split_produces_chunks_with_metadata():
    raw_doc = _make_raw_doc(3000)
    chunks = split_documents([raw_doc], config=ChunkingConfig(chunk_size=800, chunk_overlap=150))

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["course"] == "course_1"
        assert chunk.metadata["filename"] == "notes.txt"
        assert chunk.metadata["doc_type"] == "txt"
        assert "chunk_id" in chunk.metadata
        assert len(chunk.page_content) <= 800 + 50  # small tolerance for splitter separators


def test_split_respects_chunk_overlap_config():
    raw_doc = _make_raw_doc(3000)
    small_chunks = split_documents([raw_doc], config=ChunkingConfig(chunk_size=200, chunk_overlap=20))
    large_chunks = split_documents([raw_doc], config=ChunkingConfig(chunk_size=1000, chunk_overlap=100))

    assert len(small_chunks) > len(large_chunks)


def test_split_skips_empty_documents():
    empty_doc = RawDocument(text="   ", course="course_1", filename="empty.txt", doc_type="txt", page=1)
    chunks = split_documents([empty_doc])
    assert chunks == []


def test_chunk_ids_are_unique():
    raw_doc = _make_raw_doc(3000)
    chunks = split_documents([raw_doc])
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))
