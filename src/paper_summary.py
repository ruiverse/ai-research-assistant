from __future__ import annotations

from src.llm_client import LLMConfig, chat_completion
from src.prompts import PAPER_SUMMARY_PROMPT


def build_summary_prompt(paper_text: str, max_chars: int = 10000) -> str:
    """Build a bounded paper summary prompt for the LLM."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    trimmed_text = paper_text.strip()[:max_chars]
    return PAPER_SUMMARY_PROMPT.format(paper_text=trimmed_text)


def summarize_paper(
    paper_text: str,
    config: LLMConfig | None = None,
    max_chars: int = 10000,
) -> str:
    """Generate a structured paper summary from extracted PDF text."""

    if not paper_text.strip():
        raise ValueError("paper_text must not be empty")

    prompt = build_summary_prompt(paper_text, max_chars=max_chars)
    return chat_completion(prompt, config=config, max_tokens=1200)
