from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from src.retriever import (
    RetrievalResult,
    classify_chunk,
    expand_query_terms,
    fill_with_body_frontmatter,
    is_noise_like_chunk,
    retrieval_quality_multiplier,
    should_include_chunk,
    tokenize,
)
from src.text_splitter import TextChunk


@dataclass(frozen=True)
class VectorIndex:
    chunks: list[TextChunk]
    vectors: list[dict[str, float]]
    idf: dict[str, float]


def build_vector_index(chunks: list[TextChunk]) -> VectorIndex:
    """Build a small in-memory TF-IDF vector index for chunks."""

    tokenized_chunks = [tokenize(chunk.text) for chunk in chunks]
    document_frequency: Counter[str] = Counter()

    for terms in tokenized_chunks:
        document_frequency.update(set(terms))

    chunk_count = max(len(chunks), 1)
    idf = {
        term: math.log((1 + chunk_count) / (1 + frequency)) + 1
        for term, frequency in document_frequency.items()
    }

    vectors = [_build_tfidf_vector(terms, idf) for terms in tokenized_chunks]
    return VectorIndex(chunks=chunks, vectors=vectors, idf=idf)


def retrieve_vector_chunks(
    query: str,
    chunks: list[TextChunk],
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Retrieve chunks by cosine similarity over local TF-IDF vectors."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not query.strip() or not chunks:
        return []

    index = build_vector_index(chunks)
    query_terms = expand_query_terms(query, tokenize(query))
    query_vector = _build_tfidf_vector(query_terms, index.idf)
    if not query_vector:
        return []

    results: list[RetrievalResult] = []
    for chunk, vector in zip(index.chunks, index.vectors):
        if not should_include_chunk(query, chunk):
            continue

        score = _cosine_similarity(query_vector, vector) * retrieval_quality_multiplier(chunk, query)
        if score <= 0:
            continue

        matched_terms = [term for term in query_terms if term in vector]
        results.append(
            RetrievalResult(
                chunk=chunk,
                score=score,
                matched_terms=matched_terms,
            )
        )

    sorted_results = sorted(results, key=lambda result: (-result.score, result.chunk.chunk_id))
    return fill_with_body_frontmatter(query, sorted_results, chunks, top_k)


def retrieve_hybrid_chunks(
    query: str,
    chunks: list[TextChunk],
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Combine keyword and local vector retrieval scores."""

    from src.retriever import retrieve_relevant_chunks

    keyword_results = retrieve_relevant_chunks(query, chunks, top_k=top_k * 2)
    vector_results = retrieve_vector_chunks(query, chunks, top_k=top_k * 2)
    combined: dict[int, RetrievalResult] = {}

    for weight, results in ((1.0, keyword_results), (10.0, vector_results)):
        for result in results:
            existing = combined.get(result.chunk.chunk_id)
            weighted_score = result.score * weight
            if existing is None:
                combined[result.chunk.chunk_id] = RetrievalResult(
                    chunk=result.chunk,
                    score=weighted_score,
                    matched_terms=list(result.matched_terms),
                )
            else:
                combined[result.chunk.chunk_id] = RetrievalResult(
                    chunk=existing.chunk,
                    score=existing.score + weighted_score,
                    matched_terms=_merge_terms(existing.matched_terms, result.matched_terms),
                )

    combined_results = list(combined.values())
    combined_results = [
        result
        for result in combined_results
        if should_include_chunk(query, result.chunk)
    ]

    sorted_results = sorted(combined_results, key=lambda result: (-result.score, result.chunk.chunk_id))
    return fill_with_body_frontmatter(query, sorted_results, chunks, top_k)


def _build_tfidf_vector(terms: list[str], idf: dict[str, float]) -> dict[str, float]:
    term_counts = Counter(term for term in terms if term in idf)
    if not term_counts:
        return {}

    total_terms = sum(term_counts.values())
    return {
        term: (count / total_terms) * idf[term]
        for term, count in term_counts.items()
    }


def _cosine_similarity(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0

    shared_terms = set(left) & set(right)
    numerator = sum(left[term] * right[term] for term in shared_terms)
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm == 0 or right_norm == 0:
        return 0.0

    return numerator / (left_norm * right_norm)


def _merge_terms(left: list[str], right: list[str]) -> list[str]:
    merged: list[str] = []
    for term in left + right:
        if term not in merged:
            merged.append(term)
    return merged
