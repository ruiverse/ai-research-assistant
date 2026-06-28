from src.retriever import RetrievalResult
from src.rag_qa import answer_question
from src.text_splitter import TextChunk


def test_answer_question_returns_fallback_without_results():
    assert answer_question("What data is used?", []) == "当前论文片段不足以回答。"


def test_answer_question_calls_llm_with_prompt(monkeypatch):
    captured = {}

    def fake_chat_completion(prompt, config=None):
        captured["prompt"] = prompt
        return "The paper uses Sentinel-2 data."

    monkeypatch.setattr("src.rag_qa.chat_completion", fake_chat_completion)
    result = RetrievalResult(
        chunk=TextChunk(chunk_id=1, text="The paper uses Sentinel-2 data.", start_char=0, end_char=32),
        score=3.0,
        matched_terms=["sentinel-2"],
    )

    answer = answer_question("What data is used?", [result])

    assert answer == "The paper uses Sentinel-2 data."
    assert "What data is used?" in captured["prompt"]
    assert "Sentinel-2 data" in captured["prompt"]
