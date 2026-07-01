import pytest

from src.embeddings import (
    EmbeddingConfigError,
    HashingEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
    _extract_embedding_vectors,
    get_default_embedding_provider,
    load_embedding_config,
)


def test_hashing_embedding_provider_returns_normalized_vectors():
    provider = HashingEmbeddingProvider(dimensions=16)

    vectors = provider.embed_texts(["remote sensing data"])

    assert len(vectors) == 1
    assert len(vectors[0]) == 16
    assert sum(value * value for value in vectors[0]) == pytest.approx(1.0)


def test_hashing_embedding_provider_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        HashingEmbeddingProvider(dimensions=0)


def test_load_embedding_config_reads_environment(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "embedding-key")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://example.com/v1/")
    monkeypatch.setenv("EMBEDDING_MODEL", "embedding-model")

    config = load_embedding_config()

    assert config.api_key == "embedding-key"
    assert config.base_url == "https://example.com/v1"
    assert config.model == "embedding-model"


def test_load_embedding_config_requires_explicit_key_and_model(monkeypatch):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    with pytest.raises(EmbeddingConfigError):
        load_embedding_config()


def test_load_embedding_config_rejects_placeholder_key(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "你的 API Key")
    monkeypatch.setenv("EMBEDDING_MODEL", "embedding-model")

    with pytest.raises(EmbeddingConfigError, match="占位符"):
        load_embedding_config()


def test_get_default_embedding_provider_uses_local_baseline_without_env(monkeypatch):
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)

    provider = get_default_embedding_provider()

    assert isinstance(provider, HashingEmbeddingProvider)


def test_get_default_embedding_provider_uses_remote_provider_with_env(monkeypatch):
    monkeypatch.setenv("EMBEDDING_API_KEY", "embedding-key")
    monkeypatch.setenv("EMBEDDING_MODEL", "embedding-model")

    provider = get_default_embedding_provider()

    assert isinstance(provider, OpenAICompatibleEmbeddingProvider)


def test_extract_embedding_vectors_sorts_by_index():
    vectors = _extract_embedding_vectors(
        {
            "data": [
                {"index": 1, "embedding": [0, 1]},
                {"index": 0, "embedding": [1, 0]},
            ]
        }
    )

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
