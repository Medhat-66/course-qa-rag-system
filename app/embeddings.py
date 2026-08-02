"""
embeddings.py
=============

Factory for the sentence-embedding model used to vectorize chunks and
queries. Wraps ``langchain_huggingface.HuggingFaceEmbeddings`` so the rest
of the codebase depends only on this thin abstraction — swapping the
embedding model is a one-line config change (EMBEDDING_MODEL in .env).

Default model: BAAI/bge-base-en-v1.5 (per project spec).
"""

from __future__ import annotations

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.utils import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str = "BAAI/bge-base-en-v1.5") -> HuggingFaceEmbeddings:
    """
    Return a cached ``HuggingFaceEmbeddings`` instance for ``model_name``.

    Cached with ``lru_cache`` because loading the underlying transformer
    weights is expensive; we want exactly one instance per unique model
    name for the lifetime of the process.
    """
    logger.info("Loading embedding model: %s", model_name)

    encode_kwargs = {"normalize_embeddings": True}
    model_kwargs = {"device": "cpu"}

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )

    logger.info("Embedding model '%s' ready.", model_name)
    return embeddings