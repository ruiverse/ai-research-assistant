from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    chunk_id: int
    text: str
    start_char: int
    end_char: int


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

    chunks: list[TextChunk] = []
    start = 0
    chunk_id = 1

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        chunk_text = normalized[start:end].strip()
        if chunk_text:
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    start_char=start,
                    end_char=end,
                )
            )
            chunk_id += 1

        if end == len(normalized):
            break
        start = end - overlap

    return chunks

