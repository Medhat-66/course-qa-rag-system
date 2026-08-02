"""
Unit tests for app.retriever.

Uses a deterministic fake embedding function instead of downloading a real
Sentence-Transformers model, keeping the test suite fast and offline-friendly.
"""

import hashlib

import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings

from app.retriever import Retriever
from app.utils import RetrievalError


class _FakeEmbeddings(Embeddings):
    """Deterministic hash-based embeddings — good enough for retrieval-logic tests."""

    _dim = 32

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [b / 255.0 for b in digest[: self._dim]]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def sample_store() -> FAISS:
    docs = [
        LCDocument(
            page_content="Linear regression assumes a linear relationship between variables.",
            metadata={"course": "stats_101", "filename": "regression.pdf", "page": 3, "chunk_id": "a1"},
        ),
        LCDocument(
            page_content="Neural networks are composed of layers of interconnected neurons.",
            metadata={"course": "ml_201", "filename": "deep_learning.docx", "page": 1, "chunk_id": "b2"},
        ),
        LCDocument(
            page_content="Overfitting occurs when a model learns noise instead of signal.",
            metadata={"course": "ml_201", "filename": "deep_learning.docx", "page": 5, "chunk_id": "c3"},
        ),
    ]
    return FAISS.from_documents(docs, _FakeEmbeddings())


def test_similarity_search_returns_results(sample_store):
    retriever = Retriever(sample_store, top_k=2)
    results = retriever.similarity_search("What is overfitting?")
    assert len(results) <= 2
    assert all(hasattr(r, "score") for r in results)


def test_similarity_search_course_filter(sample_store):
    retriever = Retriever(sample_store, top_k=5)
    results = retriever.similarity_search("neural networks", course="ml_201")
    assert all(r.document.metadata["course"] == "ml_201" for r in results)


def test_similarity_search_empty_query_raises(sample_store):
    retriever = Retriever(sample_store, top_k=5)
    with pytest.raises(RetrievalError):
        retriever.similarity_search("   ")


def test_build_hybrid_retriever(sample_store):
    retriever = Retriever(sample_store, top_k=2)
    all_docs = list(sample_store.docstore._dict.values())
    ensemble = retriever.build_hybrid_retriever(all_docs)
    results = ensemble.invoke("overfitting noise")
    assert len(results) > 0
