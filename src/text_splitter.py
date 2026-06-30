from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    text: str
    start_char: int
    end_char: int
    page_numbers: tuple[int, ...] = ()


@dataclass(frozen=True)
class PageTextInput:
    page_number: int
    text: str


def split_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[TextChunk]:
    """Split text into overlapping chunks for later retrieval."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    normalized = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return []

    return _split_normalized_text(normalized, chunk_size=chunk_size, overlap=overlap)


def split_page_texts(
    pages: Sequence[PageTextInput],
    chunk_size: int = 1200,
    overlap: int = 200,
) -> list[TextChunk]:
    """Split page-level text into chunks and keep page-number provenance."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    normalized_pages: list[tuple[int, str]] = []
    for page in pages:
        page_text = "\n".join(line.strip() for line in page.text.splitlines() if line.strip())
        if page_text:
            normalized_pages.append((page.page_number, page_text))

    if not normalized_pages:
        return []

    combined_parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for page_number, page_text in normalized_pages:
        if combined_parts:
            combined_parts.append("\n\n")
            cursor += 2

        start = cursor
        combined_parts.append(page_text)
        cursor += len(page_text)
        page_spans.append((page_number, start, cursor))

    normalized = "".join(combined_parts)
    return _split_normalized_text(
        normalized,
        chunk_size=chunk_size,
        overlap=overlap,
        page_spans=page_spans,
    )


def _split_normalized_text(
    normalized: str,
    chunk_size: int,
    overlap: int,
    page_spans: list[tuple[int, int, int]] | None = None,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    start = 0
    chunk_id = 1

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunk_text = normalized[start:end].strip()
        if chunk_text:
            page_numbers = _page_numbers_for_span(start, end, page_spans or [])
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                    page_numbers=page_numbers,
                )
            )
            chunk_id += 1

        if end == len(normalized):
            break
        start = end - overlap

    return chunks


def _page_numbers_for_span(
    start_char: int,
    end_char: int,
    page_spans: list[tuple[int, int, int]],
) -> tuple[int, ...]:
    if not page_spans:
        return ()

    pages: list[int] = []
    for page_number, page_start, page_end in page_spans:
        if start_char < page_end and end_char > page_start:
            pages.append(page_number)

    return tuple(pages)
