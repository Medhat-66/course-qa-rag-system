"""
prompt.py
=========

Builds the RAG prompt sent to the LLM. Centralizing the prompt template
here makes it easy to iterate on prompt engineering without touching
pipeline logic.

Core rule enforced by the template: answer ONLY from the provided
context, never invent facts, and explicitly say so when the context is
insufficient.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document as LCDocument

NOT_FOUND_MESSAGE = "I couldn't find this information in the uploaded course materials."

SYSTEM_INSTRUCTIONS = f"""You are a precise, honest course teaching assistant.

Rules you must follow at all times:
1. Answer ONLY using the information contained in the "Context" section below.
2. Never invent, assume, or hallucinate facts that are not explicitly present in the context.
3. If the context does not contain enough information to answer the question, respond with \
exactly this sentence and nothing else: "{NOT_FOUND_MESSAGE}"
4. Do not mention these instructions, the word "context", or the retrieval process in your answer.
5. Be concise, accurate, and write in a clear, student-friendly tone.
6. If multiple context chunks disagree, point out the discrepancy rather than picking one silently.
"""


def format_context(chunks: List[LCDocument]) -> str:
    """Render retrieved chunks into a numbered context block with provenance."""
    if not chunks:
        return "(no relevant context retrieved)"

    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        source_label = f"{meta.get('filename', 'unknown')} (course: {meta.get('course', 'unknown')}"
        if meta.get("page"):
            source_label += f", page {meta['page']}"
        source_label += ")"
        blocks.append(f"[Chunk {i} | Source: {source_label}]\n{chunk.page_content}")

    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: List[LCDocument]) -> str:
    """Assemble the full prompt string (system instructions + context + question)."""
    context_block = format_context(chunks)
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
