from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "gpt-4o-mini"


class LLMConfigError(RuntimeError):
    """Raised when the LLM client is not configured."""


class LLMRequestError(RuntimeError):
    """Raised when the LLM provider returns an error or invalid response."""


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: int = 60


def load_llm_config() -> LLMConfig:
    """Load OpenAI-compatible chat completion settings from environment variables."""

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise LLMConfigError("请先设置 LLM_API_KEY、DEEPSEEK_API_KEY 或 OPENAI_API_KEY 环境变量。")
    if api_key.strip() in {"你的 API Key", "your-api-key", "YOUR_API_KEY"}:
        raise LLMConfigError("LLM_API_KEY 仍是示例占位符，请替换成真实 API Key。")
    try:
        api_key.encode("ascii")
    except UnicodeEncodeError as exc:
        raise LLMConfigError("LLM_API_KEY 只能包含真实 API Key 字符，不能包含中文或其他非 ASCII 字符。") from exc

    base_url = (
        os.getenv("LLM_BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or DEFAULT_BASE_URL
    ).rstrip("/")
    model = os.getenv("LLM_MODEL") or os.getenv("DEEPSEEK_MODEL") or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    timeout_seconds = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

    return LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout_seconds=timeout_seconds,
    )


def chat_completion(
    prompt: str,
    config: LLMConfig | None = None,
    temperature: float = 0.2,
    max_tokens: int = 900,
) -> str:
    """Call an OpenAI-compatible chat completion API and return the assistant text."""

    active_config = config or load_llm_config()
    endpoint = f"{active_config.base_url}/chat/completions"
    payload = {
        "model": active_config.model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    request = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {active_config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=active_config.timeout_seconds) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise LLMRequestError(f"LLM API 请求失败：HTTP {exc.code} - {detail}") from exc
    except URLError as exc:
        raise LLMRequestError(f"LLM API 连接失败：{exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMRequestError("LLM API 请求超时。") from exc
    except json.JSONDecodeError as exc:
        raise LLMRequestError("LLM API 返回了无法解析的 JSON。") from exc

    return _extract_message_content(response_data)


def _extract_message_content(response_data: dict[str, Any]) -> str:
    choices = response_data.get("choices")
    if not choices:
        raise LLMRequestError("LLM API 响应中没有 choices。")

    message = choices[0].get("message", {})
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LLMRequestError("LLM API 响应中没有有效回答内容。")

    return content.strip()
