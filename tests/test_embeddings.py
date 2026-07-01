import pytest

from src.embeddings import HashingEmbeddingProvider


def test_hashing_embedding_provider_returns_normalized_vectors():
    provider = HashingEmbeddingProvider(dimensions=16)

    vectors = provider.embed_texts(["remote sensing data"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 16
    assert sum(value * value for value in vectors[0]) == pytest.approx(1.0)


def test_hashing_embedding_provider_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        HashingEmbeddingProvider(dimensions=0)
