from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.retriever import expand_query_terms, tokenize


DEFAULT_EMBEDDING_BASE_URL = "https://api.openai.com/v1"


class EmbeddingConfigError(RuntimeError):
    """Raised when a remote embedding provider is misconfigured."""


class EmbeddingRequestError(RuntimeError):
    """Raised when a remote embedding provider returns an error."""


@dataclass(frozen=True)
class EmbeddingConfig:
    api_key: str
    base_url: str
    model: str
    timeout_seconds: int = 60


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


class OpenAICompatibleEmbeddingProvider:
    """Embedding provider for OpenAI-compatible `/embeddings` APIs."""

    def __init__(self, config: EmbeddingConfig):
        self.config = config

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        endpoint = f"{self.config.base_url}/embeddings"
        payload = {
            "model": self.config.model,
            "input": texts,
        }
        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                response_data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise EmbeddingRequestError(f"Embedding API 请求失败：HTTP {exc.code} - {detail}") from exc
        except URLError as exc:
            raise EmbeddingRequestError(f"Embedding API 连接失败：{exc.reason}") from exc
        except TimeoutError as exc:
            raise EmbeddingRequestError("Embedding API 请求超时。") from exc
        except json.JSONDecodeError as exc:
            raise EmbeddingRequestError("Embedding API 返回了无法解析的 JSON。") from exc

        return _extract_embedding_vectors(response_data)


def load_embedding_config() -> EmbeddingConfig:
    """Load explicit OpenAI-compatible embedding settings from environment variables."""

    api_key = os.getenv("EMBEDDING_API_KEY")
    model = os.getenv("EMBEDDING_MODEL")
    if not api_key or not model:
        raise EmbeddingConfigError("请先设置 EMBEDDING_API_KEY 和 EMBEDDING_MODEL 环境变量。")
    if api_key.strip() in {"你的 API Key", "your-api-key", "YOUR_API_KEY"}:
        raise EmbeddingConfigError("EMBEDDING_API_KEY 仍是示例占位符，请替换成真实 API Key。")
    try:
        api_key.encode("ascii")
    except UnicodeEncodeError as exc:
        raise EmbeddingConfigError("EMBEDDING_API_KEY 只能包含真实 API Key 字符，不能包含中文或其他非 ASCII 字符。") from exc

    base_url = os.getenv("EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_BASE_URL).rstrip("/")
    timeout_seconds = int(os.getenv("EMBEDDING_TIMEOUT_SECONDS", "60"))
    return EmbeddingConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_seconds=timeout_seconds,
    )


def get_default_embedding_provider() -> EmbeddingProvider:
    """Return remote embedding provider when explicitly configured, otherwise local baseline."""

    if os.getenv("EMBEDDING_API_KEY") or os.getenv("EMBEDDING_MODEL"):
        return OpenAICompatibleEmbeddingProvider(load_embedding_config())
    return HashingEmbeddingProvider()


def _extract_embedding_vectors(response_data: dict) -> list[list[float]]:
    data = response_data.get("data")
    if not isinstance(data, list):
        raise EmbeddingRequestError("Embedding API 响应中没有 data 列表。")

    vectors: list[list[float]] = []
    for item in sorted(data, key=lambda entry: entry.get("index", 0)):
        embedding = item.get("embedding")
        if not isinstance(embedding, list) or not all(isinstance(value, (int, float)) for value in embedding):
            raise EmbeddingRequestError("Embedding API 响应中存在无效向量。")
        vectors.append([float(value) for value in embedding])

    return vectors


def _stable_hash(text: str) -> int:
    digest = hashlib.md5(text.encode("utf-8")).hexdigest()
    return int(digest, 16)


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]
