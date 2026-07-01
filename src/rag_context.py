from __future__ import annotations

from src.prompts import RAG_QA_PROMPT
from src.retriever import RetrievalResult


def format_chunk_source(chunk_id: int, page_numbers: tuple[int, ...] = ()) -> str:
    """Format a chunk source label for context and answer citations."""

    if not page_numbers:
        return f"Chunk {chunk_id}, Page unknown"

    if len(page_numbers) == 1:
        return f"Chunk {chunk_id}, Page {page_numbers[0]}"

    pages = ", ".join(str(page) for page in page_numbers)
    return f"Chunk {chunk_id}, Pages {pages}"


def build_rag_context(results: list[RetrievalResult], max_chars: int = 4000) -> str:
    """Format retrieved chunks as bounded context for a future LLM answer step."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    context_parts: list[str] = []
    used_chars = 0

    for item in results:
        source_label = format_chunk_source(item.chunk.chunk_id, item.chunk.page_numbers)
        header = f"[{source_label} | score={item.score:.2f}]"
        body = item.chunk.text.strip()
        block = f"{header}\n{body}"

        remaining_chars = max_chars - used_chars
        if remaining_chars <= 0:
            break

        if len(block) > remaining_chars:
            block = block[: max(0, remaining_chars - 3)].rstrip() + "..."

        context_parts.append(block)
        used_chars += len(block) + 2

    return "\n\n".join(context_parts)


def build_rag_prompt(
    question: str,
    results: list[RetrievalResult],
    max_context_chars: int = 4000,
) -> str:
    """Build the final prompt that can be sent to an LLM in the next MVP step."""

    context = build_rag_context(results, max_chars=max_context_chars)
    return RAG_QA_PROMPT.format(question=question.strip(), context=context)
