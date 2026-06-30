from __future__ import annotations

from src.llm_client import LLMConfig, chat_completion
from src.prompts import REPRODUCTION_PLAN_PROMPT


def build_reproduction_plan_prompt(paper_text: str, max_chars: int = 12000) -> str:
    """Build a bounded prompt for experiment reproduction planning."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    trimmed_text = paper_text.strip()[:max_chars]
    return REPRODUCTION_PLAN_PROMPT.format(paper_text=trimmed_text)


def generate_reproduction_plan(
    paper_text: str,
    config: LLMConfig | None = None,
    max_chars: int = 12000,
) -> str:
    """Generate an experiment reproduction plan from extracted paper text."""

    if not paper_text.strip():
        raise ValueError("paper_text must not be empty")

    prompt = build_reproduction_plan_prompt(paper_text, max_chars=max_chars)
    return chat_completion(prompt, config=config, max_tokens=1500)
