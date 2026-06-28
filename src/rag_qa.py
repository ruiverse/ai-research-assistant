from __future__ import annotations

from src.llm_client import LLMConfig, chat_completion
from src.rag_context import build_rag_prompt
from src.retriever import RetrievalResult


def answer_question(
    question: str,
    retrieved_results: list[RetrievalResult],
    config: LLMConfig | None = None,
) -> str:
    """Generate a grounded answer from retrieved paper chunks."""

    if not question.strip():
        raise ValueError("question must not be empty")
    if not retrieved_results:
        return "当前论文片段不足以回答。"

    prompt = build_rag_prompt(question, retrieved_results)
    return chat_completion(prompt, config=config)
