#!/usr/bin/env python3
"""
build_database.py
==================

CLI entry point to (re)build the FAISS vector database from all documents
found under ``data/<course_name>/...``.

Usage
-----
    python build_database.py
    python build_database.py --data-dir data --vector-db-dir vector_db
"""

from __future__ import annotations

import argparse
import sys

from app.embeddings import get_embedding_model
from app.loader import load_documents
from app.splitter import ChunkingConfig, split_documents
from app.utils import get_logger, load_settings
from app.vector_store import VectorStoreManager

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build/rebuild the RAG vector database.")
    parser.add_argument("--data-dir", default=None, help="Root directory containing course folders.")
    parser.add_argument("--vector-db-dir", default=None, help="Output directory for the FAISS index.")
    parser.add_argument(
        "--embedding-model", default=None, help="Sentence-Transformers model name to use."
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings()

    data_dir = args.data_dir or settings.data_dir
    vector_db_dir = args.vector_db_dir or settings.vector_db_dir
    embedding_model_name = args.embedding_model or settings.embedding_model

    logger.info("=== Building vector database ===")
    logger.info("Data directory : %s", data_dir)
    logger.info("Vector DB dir  : %s", vector_db_dir)
    logger.info("Embedding model: %s", embedding_model_name)

    raw_documents = load_documents(data_dir)
    if not raw_documents:
        logger.error("No documents were loaded from '%s'. Aborting.", data_dir)
        return 1

    chunks = split_documents(
        raw_documents,
        config=ChunkingConfig(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap),
    )
    if not chunks:
        logger.error("Chunking produced zero chunks. Aborting.")
        return 1

    embeddings = get_embedding_model(embedding_model_name)
    manager = VectorStoreManager(vector_db_dir, embeddings)
    manager.rebuild(chunks)

    logger.info("=== Vector database build complete: %d chunks indexed ===", len(chunks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
