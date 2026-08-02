"""
utils.py
========

Cross-cutting utilities used across the RAG application:

- Centralized logging configuration
- Environment/config loading (.env)
- Small shared helper functions and custom exceptions

Keeping these concerns in one place avoids duplicated boilerplate
across modules and gives us a single source of truth for
configuration values.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str, log_file: Optional[str] = "rag_system.log") -> logging.Logger:
    """
    Return a configured logger that writes to both stdout and a rotating
    log file. Safe to call multiple times for the same ``name`` — handlers
    are only attached once.

    Parameters
    ----------
    name:
        Logger name, typically ``__name__`` of the calling module.
    log_file:
        Path (relative to project root) of the log file. Pass ``None`` to
        disable file logging (useful in tests).
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        # Already configured (e.g. re-imported module) — avoid duplicate handlers.
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        try:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            # Filesystem might be read-only in some deployment environments
            # (e.g. Streamlit Cloud). Fall back to console-only logging.
            logger.warning("Could not open log file '%s' — logging to console only.", log_file)

    logger.propagate = False
    return logger


logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Settings:
    """Immutable application configuration loaded from environment variables."""

    llm_provider: str
    openai_api_key: Optional[str]
    google_api_key: Optional[str]
    model_name: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    vector_db_dir: str
    data_dir: str

    def validate(self) -> None:
        """Raise ``ConfigurationError`` if required values for the chosen provider are missing."""
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise ConfigurationError(
                "LLM provider is 'openai' but OPENAI_API_KEY is not set in the environment."
            )
        if self.llm_provider == "gemini" and not self.google_api_key:
            raise ConfigurationError(
                "LLM provider is 'gemini' but GOOGLE_API_KEY is not set in the environment."
            )


class ConfigurationError(Exception):
    """Raised when required configuration is missing or invalid."""


class DocumentLoadError(Exception):
    """Raised when a source document cannot be parsed."""


class VectorStoreError(Exception):
    """Raised for FAISS / vector database related failures."""


class RetrievalError(Exception):
    """Raised when retrieval fails (e.g. empty index)."""


class GenerationError(Exception):
    """Raised when the LLM fails to generate a response."""


def load_settings(env_path: Optional[str] = None) -> Settings:
    """
    Load application settings from a ``.env`` file (if present) and the
    process environment. Environment variables always take precedence over
    values already present in ``os.environ``.
    """
    load_dotenv(dotenv_path=env_path, override=False)

    settings = Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "openai").strip().lower(),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        model_name=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        top_k=int(os.getenv("TOP_K", "5")),
        vector_db_dir=os.getenv("VECTOR_DB_DIR", "vector_db"),
        data_dir=os.getenv("DATA_DIR", "data"),
    )
    return settings


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_text(raw_text: str) -> str:
    """
    Normalize extracted document text.

    - Normalizes unicode (NFKC)
    - Strips control characters
    - Collapses repeated spaces/tabs
    - Collapses 3+ consecutive newlines down to 2 (paragraph boundary)
    - Trims trailing whitespace per line
    """
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = _CONTROL_CHAR_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def is_probably_empty(text: str, min_chars: int = 20) -> bool:
    """Heuristic check used to skip near-empty / junk documents."""
    return len(text.strip()) < min_chars


def ensure_dir(path: str) -> Path:
    """Create ``path`` (and parents) if missing, and return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
