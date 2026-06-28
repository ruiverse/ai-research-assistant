from src.paper_summary import build_summary_prompt, summarize_paper


def test_build_summary_prompt_limits_text_length():
    prompt = build_summary_prompt("a" * 200, max_chars=20)

    assert "a" * 20 in prompt
    assert "a" * 21 not in prompt
    assert "研究问题" in prompt


def test_summarize_paper_calls_llm(monkeypatch):
    captured = {}

    def fake_chat_completion(prompt, config=None, max_tokens=1200):
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return "structured summary"

    monkeypatch.setattr("src.paper_summary.chat_completion", fake_chat_completion)

    summary = summarize_paper("paper text")

    assert summary == "structured summary"
    assert "paper text" in captured["prompt"]
    assert captured["max_tokens"] == 1200
