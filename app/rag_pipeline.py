"""
rag_pipeline.py
================

End-to-end orchestration: question -> retrieval -> prompt -> LLM -> answer.

The LLM provider is configurable (OpenAI or Google Gemini) via
``Settings.llm_provider``. This module is the only place that touches the
LLM SDKs directly, so swapping/adding providers stays localized.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Optional

from langchain_core.documents import Document as LCDocument

from app.prompt import NOT_FOUND_MESSAGE, build_prompt
from app.retriever import Retriever, RetrievedChunk
from app.utils import GenerationError, Settings, get_logger

logger = get_logger(__name__)


@dataclass
class Source:
    """A single citation surfaced to the user alongside the answer."""

    filename: str
    course: str
    page: Optional[int]
    score: float


@dataclass
class RAGResponse:
    answer: str
    sources: List[Source] = field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)


def _get_llm(settings: Settings):
    """Instantiate the configured chat model. Raises ConfigurationError early via settings.validate()."""
    settings.validate()

    if settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.model_name,
            api_key=settings.openai_api_key,
            temperature=0.1,
        )
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.model_name,
            google_api_key=settings.google_api_key,
            temperature=0.1,
        )

    raise GenerationError(f"Unsupported LLM provider: '{settings.llm_provider}'")


class RAGPipeline:
    """High-level façade used by the Streamlit UI and CLI tools."""

    def __init__(self, retriever: Retriever, settings: Settings) -> None:
        self.retriever = retriever
        self.settings = settings
        self._llm = None  # lazily instantiated

    @property
    def llm(self):
        if self._llm is None:
            self._llm = _get_llm(self.settings)
        return self._llm

    def answer(
        self,
        question: str,
        course: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> RAGResponse:
        """Run the full pipeline and return a structured response with sources."""
        retrieved = self.retriever.similarity_search(question, top_k=top_k, course=course)

        if not retrieved:
            logger.info("No chunks retrieved for question — returning not-found message.")
            return RAGResponse(answer=NOT_FOUND_MESSAGE, sources=[], retrieved_chunks=[])

        chunks: List[LCDocument] = [rc.document for rc in retrieved]
        prompt_text = build_prompt(question, chunks)

        try:
            llm_response = self.llm.invoke(prompt_text)
            raw_content = getattr(llm_response, "content", str(llm_response))
            answer_text = self._normalize_content(raw_content).strip()
        except Exception as exc:  # noqa: BLE001
            logger.error("LLM generation failed: %s", exc)
            raise GenerationError(f"The language model failed to generate a response: {exc}") from exc

        sources = self._build_sources(retrieved) if NOT_FOUND_MESSAGE not in answer_text else []

        return RAGResponse(answer=answer_text, sources=sources, retrieved_chunks=retrieved)

    def answer_stream(
        self,
        question: str,
        course: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> Iterator[str]:
        """
        Streaming variant used by the Streamlit UI for a live "typing"
        effect. Yields answer text chunks as they arrive from the LLM.
        """
        retrieved = self.retriever.similarity_search(question, top_k=top_k, course=course)
        if not retrieved:
            yield NOT_FOUND_MESSAGE
            return

        chunks: List[LCDocument] = [rc.document for rc in retrieved]
        prompt_text = build_prompt(question, chunks)

        try:
            for part in self.llm.stream(prompt_text):
                raw_piece = getattr(part, "content", "")
                text_piece = self._normalize_content(raw_piece)
                if text_piece:
                    yield text_piece
        except Exception as exc:  # noqa: BLE001
            logger.error("Streaming generation failed: %s", exc)
            raise GenerationError(f"The language model failed to generate a response: {exc}") from exc

    @staticmethod
    def _normalize_content(content) -> str:
        """Gemini sometimes returns content as a list of parts instead of a plain string."""
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("text", ""))
            return "".join(parts)
        return str(content)

    @staticmethod
    def _build_sources(retrieved: List[RetrievedChunk]) -> List[Source]:
        seen = set()
        sources: List[Source] = []
        for rc in retrieved:
            meta = rc.document.metadata
            key = (meta.get("filename"), meta.get("page"))
            if key in seen:
                continue
            seen.add(key)
            sources.append(
                Source(
                    filename=meta.get("filename", "unknown"),
                    course=meta.get("course", "unknown"),
                    page=meta.get("page"),
                    score=round(rc.score, 4),
                )
            )
        return sources