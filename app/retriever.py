"""
retriever.py
============

Retrieval layer on top of the FAISS vector store.

Provides:
- Plain similarity search (with relevance scores)
- Optional course filtering
- Bonus: Hybrid retrieval combining FAISS (dense) with BM25 (sparse)
  via LangChain's ``EnsembleRetriever``, useful for keyword-heavy queries
  (e.g. exact terms, codes, names) that pure embeddings sometimes miss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    try:
        from langchain_classic.retrievers import EnsembleRetriever
    except ImportError:
        from langchain.retrievers.ensemble import EnsembleRetriever

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument

from app.utils import RetrievalError, get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score for UI display."""

    document: LCDocument
    score: float


class Retriever:
    """
    Wraps a FAISS store and exposes course-filterable similarity search,
    plus an optional hybrid (BM25 + dense) mode.
    """

    def __init__(self, vector_store: FAISS, top_k: int = 5) -> None:
        self.vector_store = vector_store
        self.top_k = top_k
        self._bm25_retriever: Optional[BM25Retriever] = None

    # --------------------------------------------------------------- #
    # Dense (FAISS) similarity search
    # --------------------------------------------------------------- #

    def similarity_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        course: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Return the top-k most similar chunks to ``query``, optionally
        restricted to a single course.
        """
        if not query or not query.strip():
            raise RetrievalError("Query must not be empty.")

        k = top_k or self.top_k
        filter_dict = {"course": course} if course and course.lower() != "all courses" else None

        try:
            results = self.vector_store.similarity_search_with_relevance_scores(
                query, k=k, filter=filter_dict
            )
        except Exception as exc:  # noqa: BLE001
            raise RetrievalError(f"Similarity search failed: {exc}") from exc

        chunks = [RetrievedChunk(document=doc, score=score) for doc, score in results]
        logger.info("Retrieved %d chunk(s) for query (course filter=%s).", len(chunks), course)
        return chunks

    # --------------------------------------------------------------- #
    # Hybrid retrieval (BM25 + FAISS)
    # --------------------------------------------------------------- #

    def build_hybrid_retriever(
        self, all_documents: List[LCDocument], dense_weight: float = 0.6
    ) -> EnsembleRetriever:
        """
        Build (and cache) an ``EnsembleRetriever`` combining sparse BM25
        keyword matching with dense FAISS similarity search.

        ``all_documents`` must be the full corpus of chunks currently in
        the index (BM25 needs the raw corpus, unlike FAISS which only
        needs the persisted index).
        """
        if self._bm25_retriever is None:
            self._bm25_retriever = BM25Retriever.from_documents(all_documents)
            self._bm25_retriever.k = self.top_k

        dense_retriever = self.vector_store.as_retriever(search_kwargs={"k": self.top_k})

        ensemble = EnsembleRetriever(
            retrievers=[dense_retriever, self._bm25_retriever],
            weights=[dense_weight, 1 - dense_weight],
        )
        logger.info("Hybrid (BM25 + FAISS) retriever built with dense_weight=%.2f.", dense_weight)
        return ensemble