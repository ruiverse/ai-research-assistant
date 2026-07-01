import pytest

from src.text_splitter import TextChunk
from src.vector_store import build_dense_vector_index, cosine_similarity, search_dense_vector_index


def test_build_dense_vector_index_requires_matching_lengths():
    chunks = [TextChunk(chunk_id=1, text="a", start_char=0, end_char=1)]

    with pytest.raises(ValueError):
        build_dense_vector_index(chunks, [])


def test_search_dense_vector_index_returns_nearest_chunk():
    chunks = [
        TextChunk(chunk_id=1, text="remote sensing", start_char=0, end_char=14),
        TextChunk(chunk_id=2, text="language model", start_char=15, end_char=29),
    ]
    index = build_dense_vector_index(chunks, [[1.0, 0.0], [0.0, 1.0]])

    results = search_dense_vector_index([0.9, 0.1], index, top_k=1)

    assert results[0].chunk.chunk_id == 1


def test_cosine_similarity_handles_invalid_vectors():
    assert cosine_similarity([1.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
