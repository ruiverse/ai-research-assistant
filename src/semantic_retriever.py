from __future__ import annotations

from src.embeddings import EmbeddingProvider, get_default_embedding_provider
from src.retriever import (
    RetrievalResult,
    fill_with_body_frontmatter,
    retrieval_quality_multiplier,
    should_include_chunk,
)
from src.text_splitter import TextChunk
from src.vector_store import build_dense_vector_index, search_dense_vector_index


def retrieve_semantic_chunks(
    query: str,
    chunks: list[TextChunk],
    top_k: int = 5,
    provider: EmbeddingProvider | None = None,
) -> list[RetrievalResult]:
    """Retrieve chunks through a pluggable embedding provider."""

    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if not query.strip() or not chunks:
        return []

    active_provider = provider or get_default_embedding_provider()
    candidate_chunks = [chunk for chunk in chunks if should_include_chunk(query, chunk)]
    if not candidate_chunks:
        return []

    chunk_vectors = active_provider.embed_texts([chunk.text for chunk in candidate_chunks])
    query_vector = active_provider.embed_texts([query])[0]
    index = build_dense_vector_index(candidate_chunks, chunk_vectors)
    raw_results = search_dense_vector_index(query_vector, index, top_k=max(top_k * 2, top_k))

    scored_results = [
        RetrievalResult(
            chunk=result.chunk,
            score=result.score * retrieval_quality_multiplier(result.chunk, query),
            matched_terms=list(result.matched_terms),
        )
        for result in raw_results
    ]
    scored_results = [result for result in scored_results if result.score > 0]
    sorted_results = sorted(scored_results, key=lambda result: (-result.score, result.chunk.chunk_id))

    return fill_with_body_frontmatter(query, sorted_results, chunks, top_k)
