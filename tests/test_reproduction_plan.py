from src.reproduction_plan import build_reproduction_plan_prompt, generate_reproduction_plan


def test_build_reproduction_plan_prompt_limits_text_length():
    prompt = build_reproduction_plan_prompt("a" * 200, max_chars=30)

    assert "a" * 30 in prompt
    assert "a" * 31 not in prompt
    assert "复现目标" in prompt
    assert "TODO checklist" in prompt


def test_generate_reproduction_plan_calls_llm(monkeypatch):
    captured = {}

    def fake_chat_completion(prompt, config=None, max_tokens=1500):
        captured["prompt"] = prompt
        captured["max_tokens"] = max_tokens
        return "reproduction plan"

    monkeypatch.setattr("src.reproduction_plan.chat_completion", fake_chat_completion)

    plan = generate_reproduction_plan("paper text")

    assert plan == "reproduction plan"
    assert "paper text" in captured["prompt"]
    assert captured["max_tokens"] == 1500
