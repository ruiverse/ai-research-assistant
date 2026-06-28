import pytest

from src.llm_client import LLMConfigError, _extract_message_content, load_llm_config


def test_load_llm_config_reads_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1/")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    config = load_llm_config()

    assert config.api_key == "test-key"
    assert config.base_url == "https://example.com/v1"
    assert config.model == "test-model"


def test_load_llm_config_reads_deepseek_environment(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-flash")

    config = load_llm_config()

    assert config.api_key == "deepseek-key"
    assert config.base_url == "https://api.deepseek.com"
    assert config.model == "deepseek-v4-flash"


def test_load_llm_config_requires_api_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(LLMConfigError):
        load_llm_config()


def test_load_llm_config_rejects_placeholder_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "你的 API Key")

    with pytest.raises(LLMConfigError, match="占位符"):
        load_llm_config()


def test_load_llm_config_rejects_non_ascii_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "sk-中文")

    with pytest.raises(LLMConfigError, match="非 ASCII"):
        load_llm_config()


def test_extract_message_content_returns_assistant_text():
    data = {
        "choices": [
            {
                "message": {
                    "content": "  answer text  ",
                }
            }
        ]
    }

    assert _extract_message_content(data) == "answer text"
