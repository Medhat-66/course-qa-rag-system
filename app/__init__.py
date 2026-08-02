"""
Standard Course Q&A RAG System
==============================

A modular, production-grade Retrieval-Augmented Generation (RAG)
application for answering student questions strictly from course
materials (PDF, DOCX, TXT, CSV).

Modules
-------
loader        : Multi-format document loading & text extraction
splitter      : Text cleaning & chunking
embeddings    : Embedding model factory (Sentence-Transformers)
vector_store  : FAISS-backed persistent vector database
retriever     : Similarity / hybrid (BM25 + FAISS) retrieval
prompt        : RAG prompt construction
rag_pipeline  : End-to-end orchestration (question -> answer + sources)
utils         : Logging, config loading, shared helpers
"""

__version__ = "1.0.0"
