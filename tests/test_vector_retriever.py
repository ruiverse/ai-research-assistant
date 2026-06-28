from src.text_splitter import TextChunk
from src.vector_retriever import build_vector_index, retrieve_hybrid_chunks, retrieve_vector_chunks


def test_build_vector_index_creates_vectors_for_chunks():
    chunks = [
        TextChunk(chunk_id=1, text="remote sensing dataset", start_char=0, end_char=22),
        TextChunk(chunk_id=2, text="language model prompt", start_char=23, end_char=44),
    ]

    index = build_vector_index(chunks)

    assert len(index.vectors) == 2
    assert "dataset" in index.idf


def test_retrieve_vector_chunks_returns_semantically_expanded_chinese_query_match():
    chunks = [
        TextChunk(chunk_id=1, text="The paper discusses AI applications in geoscience.", start_char=0, end_char=53),
        TextChunk(chunk_id=2, text="References.", start_char=54, end_char=65),
    ]

    results = retrieve_vector_chunks("这篇论文主要讨论什么问题？", chunks, top_k=1)

    assert results
    assert results[0].chunk.chunk_id == 1


def test_retrieve_hybrid_chunks_combines_keyword_and_vector_results():
    chunks = [
        TextChunk(chunk_id=1, text="The Mars crater dataset reports F1 score.", start_char=0, end_char=42),
        TextChunk(chunk_id=2, text="Unrelated text.", start_char=43, end_char=58),
    ]

    results = retrieve_hybrid_chunks("Mars dataset", chunks, top_k=1)

    assert results[0].chunk.chunk_id == 1


def test_retrieve_hybrid_chunks_downranks_reference_chunks():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Abstract. This study aims to address lunar surface research questions.",
            start_char=0,
            end_char=70,
        ),
        TextChunk(
            chunk_id=20,
            text=(
                "[1] SMITH J, WANG Y, et al. Lunar research article. Journal of Planetary "
                "Science, 2018. [2] DOE J, et al. Study of lunar samples. Conference "
                "Proceedings, 2020."
            ),
            start_char=1000,
            end_char=1170,
        ),
    ]

    results = retrieve_hybrid_chunks("论文研究问题是什么？", chunks, top_k=1)

    assert results[0].chunk.chunk_id == 1


def test_retrieve_hybrid_chunks_filters_metadata_for_research_question():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Abstract. This paper aims to investigate space weather prediction methods.",
            start_char=0,
            end_char=74,
        ),
        TextChunk(
            chunk_id=2,
            text=(
                "Chinese Academy of Sciences, Beijing. 国家自然科学基金项目共同资助。"
                "2024-11-01 收到原稿. Open access article under the CC-BY License."
            ),
            start_char=75,
            end_char=190,
        ),
    ]

    results = retrieve_hybrid_chunks("论文研究问题是什么？", chunks, top_k=1)

    assert results[0].chunk.chunk_id == 1


def test_retrieve_hybrid_chunks_filters_numeric_chunks_for_research_question():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Abstract. This study investigates lunar regolith composition from spectroscopy.",
            start_char=0,
            end_char=78,
        ),
        TextChunk(
            chunk_id=2,
            text="1.31\n0.27\n0.02\n0.30\n20.56\n15071\n1.27\n0.23",
            start_char=79,
            end_char=140,
        ),
    ]

    results = retrieve_hybrid_chunks("论文研究问题是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_retrieve_hybrid_chunks_filters_low_text_density_fragments():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Introduction. The paper aims to investigate lunar regolith composition using Chang'e observations.",
            start_char=0,
            end_char=95,
        ),
        TextChunk(
            chunk_id=2,
            text="0.13 0.25 1.31\n20.56\n15071\n0.14",
            start_char=96,
            end_char=136,
        ),
    ]

    results = retrieve_hybrid_chunks("论文的研究目的是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_retrieve_hybrid_chunks_filters_numeric_run_with_some_text():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Introduction. The paper investigates lunar regolith using Chang'e mission data.",
            start_char=0,
            end_char=79,
        ),
        TextChunk(
            chunk_id=2,
            text="20.56\n15071\n1.27\n0.23\n0.14\n0.33\n24.60\npaper research",
            start_char=80,
            end_char=150,
        ),
    ]

    results = retrieve_hybrid_chunks("论文研究问题是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_retrieve_hybrid_chunks_filters_formula_for_research_question():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Introduction. This paper investigates lunar regolith roughness using photometric observations.",
            start_char=0,
            end_char=90,
        ),
        TextChunk(
            chunk_id=2,
            text="R(i, e, alpha) = K ω0\nμ0e\nμ0e + μe\n[\nP(α)+\nH(μ0e/K, ω0) H(μe/K, ω0) -1\n]",
            start_char=91,
            end_char=180,
        ),
    ]

    results = retrieve_hybrid_chunks("论文研究问题是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_retrieve_hybrid_chunks_fills_with_body_frontmatter_when_sparse():
    chunks = [
        TextChunk(chunk_id=1, text="Abstract. This paper investigates lunar soil properties.", start_char=0, end_char=57),
        TextChunk(chunk_id=2, text="Introduction. The study compares photometric models.", start_char=58, end_char=112),
        TextChunk(chunk_id=3, text="20.56\n15071\n1.27\n0.23\n0.14\n0.33", start_char=113, end_char=150),
    ]

    results = retrieve_hybrid_chunks("论文研究问题是什么？", chunks, top_k=3)

    assert [result.chunk.chunk_id for result in results] == [1, 2]
