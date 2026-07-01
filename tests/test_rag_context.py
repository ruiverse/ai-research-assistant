from src.rag_context import build_rag_context, build_rag_prompt, format_chunk_source
from src.retriever import RetrievalResult
from src.text_splitter import TextChunk


def test_build_rag_context_formats_retrieval_results():
    result = RetrievalResult(
        chunk=TextChunk(
            chunk_id=3,
            text="The method uses Sentinel-2 data.",
            start_char=0,
            end_char=32,
            page_numbers=(2,),
        ),
        score=4.25,
        matched_terms=["sentinel-2"],
    )

    context = build_rag_context([result])

    assert "[Chunk 3, Page 2 | score=4.25]" in context
    assert "Sentinel-2 data" in context


def test_build_rag_context_respects_max_chars():
    result = RetrievalResult(
        chunk=TextChunk(chunk_id=1, text="a" * 100, start_char=0, end_char=100),
        score=1.0,
        matched_terms=["a"],
    )

    context = build_rag_context([result], max_chars=40)

    assert len(context) <= 40
    assert context.endswith("...")


def test_build_rag_prompt_includes_question_and_context():
    result = RetrievalResult(
        chunk=TextChunk(chunk_id=2, text="The paper evaluates accuracy and F1 score.", start_char=0, end_char=43),
        score=3.5,
        matched_terms=["f1"],
    )

    prompt = build_rag_prompt("What metrics are used?", [result])

    assert "What metrics are used?" in prompt
    assert "[Chunk 2, Page unknown | score=3.50]" in prompt
    assert "[Chunk 3, Page 2]" in prompt
    assert "accuracy and F1 score" in prompt


def test_format_chunk_source_handles_multiple_pages():
    assert format_chunk_source(4, (2, 3)) == "Chunk 4, Pages 2, 3"
