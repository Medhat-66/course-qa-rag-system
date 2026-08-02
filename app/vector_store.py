"""
vector_store.py
================

Thin, well-tested wrapper around LangChain's FAISS vector store providing:

- Building an index from scratch
- Persisting to / loading from disk
- Rebuilding (full re-index)
- Basic health checks (empty index detection)

Keeping FAISS-specific concerns isolated here means ``retriever.py`` and
``rag_pipeline.py`` never touch FAISS directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document as LCDocument
from langchain_core.embeddings import Embeddings

from app.utils import VectorStoreError, ensure_dir, get_logger

logger = get_logger(__name__)

_INDEX_FILE = "index.faiss"


class VectorStoreManager:
    """Manages the lifecycle of a persisted FAISS index."""

    def __init__(self, persist_dir: str, embeddings: Embeddings) -> None:
        self.persist_dir = Path(persist_dir)
        self.embeddings = embeddings
        self._store: Optional[FAISS] = None

    # --------------------------------------------------------------- #
    # Build / persist
    # --------------------------------------------------------------- #

    def build(self, documents: List[LCDocument]) -> FAISS:
        """Build a brand-new FAISS index from ``documents`` and persist it."""
        if not documents:
            raise VectorStoreError("Cannot build a vector index from zero documents.")

        logger.info("Building FAISS index from %d chunk(s)...", len(documents))
        store = FAISS.from_documents(documents, self.embeddings)
        self._store = store
        self.save(store)
        logger.info("FAISS index built and persisted to '%s'.", self.persist_dir)
        return store

    def save(self, store: Optional[FAISS] = None) -> None:
        store = store or self._store
        if store is None:
            raise VectorStoreError("No in-memory vector store to save.")
        ensure_dir(str(self.persist_dir))
        store.save_local(str(self.persist_dir))

    def load(self) -> FAISS:
        """Load a previously persisted index from disk."""
        index_path = self.persist_dir / _INDEX_FILE
        if not index_path.exists():
            raise VectorStoreError(
                f"No vector index found at '{self.persist_dir}'. "
                "Run build_database.py first to create it."
            )
        logger.info("Loading FAISS index from '%s'...", self.persist_dir)
        store = FAISS.load_local(
            str(self.persist_dir),
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self._store = store
        logger.info("FAISS index loaded (%d vectors).", store.index.ntotal)
        return store

    def exists(self) -> bool:
        return (self.persist_dir / _INDEX_FILE).exists()

    # --------------------------------------------------------------- #
    # Mutation
    # --------------------------------------------------------------- #

    def add_documents(self, documents: List[LCDocument]) -> None:
        """Add new chunks (e.g. a freshly uploaded file) to an existing index."""
        if not documents:
            return
        if self._store is None:
            self._store = self.load() if self.exists() else None

        if self._store is None:
            self.build(documents)
            return

        self._store.add_documents(documents)
        self.save()
        logger.info("Added %d chunk(s) to existing index.", len(documents))

    def rebuild(self, documents: List[LCDocument]) -> FAISS:
        """Full rebuild — discards any existing index."""
        logger.info("Rebuilding vector database from scratch...")
        return self.build(documents)

    # --------------------------------------------------------------- #
    # Accessors
    # --------------------------------------------------------------- #

    def get_store(self) -> FAISS:
        if self._store is not None:
            return self._store
        return self.load()

    def is_empty(self) -> bool:
        try:
            store = self.get_store()
        except VectorStoreError:
            return True
        return store.index.ntotal == 0
