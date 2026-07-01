from __future__ import annotations

import hashlib
import math
from typing import Protocol

from src.retriever import expand_query_terms, tokenize


class EmbeddingProvider(Protocol):
    """Provider interface for local or remote embedding backends."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class HashingEmbeddingProvider:
    """Small deterministic embedding baseline with no external dependencies.

    This is a provider-shaped placeholder for MVP 0.6. It keeps the retrieval
    layer compatible with future sentence-transformers or API embeddings while
    remaining fully local for tests and demos.
    """

    def __init__(self, dimensions: int = 128):
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        terms = expand_query_terms(text, tokenize(text))
        vector = [0.0] * self.dimensions

        for term in terms:
            index = _stable_hash(term) % self.dimensions
            vector[index] += 1.0

        return _l2_normalize(vector)


def _stable_hash(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest, 16)


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
