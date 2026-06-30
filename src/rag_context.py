from __future__ import annotations

from src.prompts import RAG_QA_PROMPT
from src.retriever import RetrievalResult


def build_rag_context(results: list[RetrievalResult], max_chars: int = 4000) -> str:
    """Format retrieved chunks as bounded context for a future LLM answer step."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    context_parts: list[str] = []
    used_chars = 0

    for item in results:
        page_label = (
            "pages=" + ",".join(str(page) for page in item.chunk.page_numbers)
            if item.chunk.page_numbers
            else "pages=unknown"
        )
        header = f"[Chunk {item.chunk.chunk_id} | {page_label} | score={item.score:.2f}]"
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
