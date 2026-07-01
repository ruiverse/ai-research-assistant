from __future__ import annotations

import math
from dataclasses import dataclass

from src.retriever import RetrievalResult
from src.text_splitter import TextChunk


@dataclass(frozen=True)
class DenseVectorIndex:
    chunks: list[TextChunk]
    vectors: list[list[float]]


def build_dense_vector_index(
    chunks: list[TextChunk],
    vectors: list[list[float]],
) -> DenseVectorIndex:
    """Build an in-memory dense vector index for semantic retrieval."""

    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors must have the same length")
    return DenseVectorIndex(chunks=chunks, vectors=vectors)


def search_dense_vector_index(
    query_vector: list[float],
    index: DenseVectorIndex,
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Search a dense vector index using cosine similarity."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not query_vector:
        return []

    results: list[RetrievalResult] = []
    for chunk, vector in zip(index.chunks, index.vectors):
        score = cosine_similarity(query_vector, vector)
        if score <= 0:
            continue
        results.append(RetrievalResult(chunk=chunk, score=score, matched_terms=["semantic"]))

    return sorted(results, key=lambda result: (-result.score, result.chunk.chunk_id))[:top_k]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0

    numerator = sum(left_value * right_value for left_value, right_value in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0

    return numerator / (left_norm * right_norm)
