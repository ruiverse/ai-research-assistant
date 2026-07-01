import pytest

from src.semantic_retriever import retrieve_semantic_chunks
from src.text_splitter import TextChunk


class DummyEmbeddingProvider:
    def __init__(self, vectors_by_text: dict[str, list[float]]):
        self.vectors_by_text = vectors_by_text

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.vectors_by_text[text] for text in texts]


def test_retrieve_semantic_chunks_uses_injected_provider():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="This paper uses a remote sensing dataset for land cover analysis and evaluates classification accuracy.",
            start_char=0,
            end_char=98,
        ),
        TextChunk(
            chunk_id=2,
            text="The appendix discusses language model prompting for unrelated document generation tasks.",
            start_char=99,
            end_char=181,
        ),
    ]
    provider = DummyEmbeddingProvider(
        {
            "This paper uses a remote sensing dataset for land cover analysis and evaluates classification accuracy.": [1.0, 0.0],
            "The appendix discusses language model prompting for unrelated document generation tasks.": [0.0, 1.0],
            "dataset question": [0.9, 0.1],
        }
    )

    results = retrieve_semantic_chunks("dataset question", chunks, top_k=1, provider=provider)

    assert results[0].chunk.chunk_id == 1
    assert results[0].matched_terms == ["semantic"]


def test_retrieve_semantic_chunks_filters_reference_noise():
    chunks = [
        TextChunk(chunk_id=1, text="Abstract. This study investigates lunar soil.", start_char=0, end_char=46),
        TextChunk(
            chunk_id=2,
            text="[1] SMITH J, et al. Journal of Lunar Science, 2020. [2] DOE J, et al. Conference Proceedings, 2021.",
            start_char=47,
            end_char=150,
        ),
    ]
    provider = DummyEmbeddingProvider(
        {
            "Abstract. This study investigates lunar soil.": [1.0, 0.0],
            "[1] SMITH J, et al. Journal of Lunar Science, 2020. [2] DOE J, et al. Conference Proceedings, 2021.": [0.0, 1.0],
            "论文研究问题是什么？": [0.0, 1.0],
        }
    )

    results = retrieve_semantic_chunks("论文研究问题是什么？", chunks, top_k=2, provider=provider)

    assert results
    assert all(result.chunk.chunk_id != 2 for result in results)


def test_retrieve_semantic_chunks_rejects_invalid_top_k():
    with pytest.raises(ValueError):
        retrieve_semantic_chunks("query", [], top_k=0)
