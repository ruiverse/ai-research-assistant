from src.retriever import (
    CONTENT_BODY,
    CONTENT_FORMULA,
    CONTENT_METADATA,
    CONTENT_NUMERIC_TABLE,
    CONTENT_REFERENCE,
    RetrievalResult,
    classify_chunk,
    fill_with_body_frontmatter,
    is_soft_body_candidate,
    is_formula_like_chunk,
    is_metadata_like_chunk,
    is_low_text_density_chunk,
    is_numeric_table_like_chunk,
    is_reference_like_chunk,
    retrieve_relevant_chunks,
    should_include_chunk,
)
from src.text_splitter import TextChunk


def test_retrieve_relevant_chunks_returns_best_keyword_match():
    chunks = [
        TextChunk(chunk_id=1, text="We introduce a transformer for image classification.", start_char=0, end_char=58),
        TextChunk(chunk_id=2, text="The experiment uses the Mars crater dataset and reports F1 score.", start_char=59, end_char=124),
    ]

    results = retrieve_relevant_chunks("Mars dataset metrics", chunks, top_k=1)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == 2
    assert "dataset" in results[0].matched_terms


def test_retrieve_relevant_chunks_supports_chinese_query_spans():
    chunks = [
        TextChunk(chunk_id=1, text="本文使用遥感影像数据集进行变化检测实验。", start_char=0, end_char=20),
        TextChunk(chunk_id=2, text="模型结构包括编码器和解码器。", start_char=21, end_char=36),
    ]

    results = retrieve_relevant_chunks("数据集", chunks, top_k=2)

    assert results
    assert results[0].chunk.chunk_id == 1


def test_retrieve_relevant_chunks_handles_empty_query():
    chunks = [TextChunk(chunk_id=1, text="sample text", start_char=0, end_char=11)]

    assert retrieve_relevant_chunks("", chunks) == []


def test_retrieve_relevant_chunks_expands_chinese_research_question_to_english_terms():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Advancing geoscience with AI. Artificial intelligence is enabling geoscience research.",
            start_char=0,
            end_char=86,
        ),
        TextChunk(
            chunk_id=2,
            text="References and acknowledgements.",
            start_char=87,
            end_char=119,
        ),
    ]

    results = retrieve_relevant_chunks("这篇论文主要讨论什么问题？", chunks, top_k=1)

    assert results
    assert results[0].chunk.chunk_id == 1
    assert any(term in results[0].matched_terms for term in ["main", "research", "problem"])


def test_retrieve_relevant_chunks_falls_back_to_first_chunks_for_unmatched_chinese_query():
    chunks = [
        TextChunk(chunk_id=1, text="Opening abstract text.", start_char=0, end_char=22),
        TextChunk(chunk_id=2, text="Later body text.", start_char=23, end_char=39),
    ]

    results = retrieve_relevant_chunks("完全无法匹配的中文问题", chunks, top_k=1)

    assert len(results) == 1
    assert results[0].chunk.chunk_id == 1
    assert results[0].matched_terms == ["fallback:first_chunks"]


def test_reference_like_chunks_are_detected():
    text = """
    [5]
    SATO H, ROBINSON M S, HAPKE B, et al. Resolved Hapke parameter maps.
    Journal of Geophysical Research: Planets, 2012, 117(E12): E00H15.
    [6]
    HAPKE B, DENEVI B, SATO H, et al. Cambridge University Press, 2017.
    """

    assert is_reference_like_chunk(text)


def test_retrieve_relevant_chunks_downranks_reference_chunks_for_research_question():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Abstract. This paper aims to investigate lunar regolith properties using remote sensing observations.",
            start_char=0,
            end_char=92,
        ),
        TextChunk(
            chunk_id=22,
            text=(
                "[5] SATO H, ROBINSON M S, HAPKE B, et al. Journal of Geophysical Research: "
                "Planets, 2012, 117(E12): E00H15. [6] HAPKE B, DENEVI B, SATO H, et al. "
                "Cambridge University Press, 2017."
            ),
            start_char=2000,
            end_char=2190,
        ),
    ]

    results = retrieve_relevant_chunks("论文研究问题是什么？", chunks, top_k=1)

    assert results[0].chunk.chunk_id == 1


def test_metadata_like_chunks_are_detected():
    text = """
    Center for Excellence in Comparative Planetology, Chinese Academy of Sciences.
    中国科学院重点部署科研专项和国家自然科学基金项目共同资助。
    2024-11-01 收到原稿, 2024-12-16 收到修定稿。
    This is an open access article under the CC-BY 4.0 License.
    """

    assert is_metadata_like_chunk(text)


def test_retrieve_relevant_chunks_filters_metadata_for_research_question():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Abstract. This study investigates how lunar surface composition can be mapped from spectral observations.",
            start_char=0,
            end_char=98,
        ),
        TextChunk(
            chunk_id=2,
            text=(
                "Center for Excellence in Comparative Planetology, Chinese Academy of Sciences. "
                "国家自然科学基金项目共同资助。2024-11-01 收到原稿。"
                "This is an open access article under the CC-BY 4.0 License."
            ),
            start_char=99,
            end_char=230,
        ),
    ]

    results = retrieve_relevant_chunks("论文研究问题是什么？", chunks, top_k=1)

    assert results[0].chunk.chunk_id == 1


def test_numeric_table_like_chunks_are_detected():
    text = """
    1.31
    0.27
    0.02
    0.30
    20.56
    15071
    1.27
    0.23
    """

    assert is_numeric_table_like_chunk(text)


def test_low_text_density_chunks_are_detected():
    text = "1.31\n0.27\n0.02\n0.30\n20.56\n15071\n1.27\n0.23\n0.14"

    assert is_low_text_density_chunk(text)


def test_retrieve_relevant_chunks_filters_numeric_chunks_for_research_question():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Abstract. This paper investigates the composition of lunar regolith using spectral observations.",
            start_char=0,
            end_char=91,
        ),
        TextChunk(
            chunk_id=2,
            text="1.31\n0.27\n0.02\n0.30\n20.56\n15071\n1.27\n0.23",
            start_char=92,
            end_char=150,
        ),
    ]

    results = retrieve_relevant_chunks("论文研究问题是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_retrieve_relevant_chunks_filters_short_layout_fragments_for_conceptual_query():
    chunks = [
        TextChunk(
            chunk_id=1,
            text="Introduction. The paper aims to understand lunar regolith composition from Chang'e mission observations.",
            start_char=0,
            end_char=101,
        ),
        TextChunk(
            chunk_id=2,
            text="0.13 0.25 1.31\n20.56\n15071\n0.14",
            start_char=102,
            end_char=140,
        ),
    ]

    results = retrieve_relevant_chunks("论文的研究目的是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_numeric_table_detection_handles_long_numeric_run_with_some_text():
    text = """
    20.56
    15071
    1.27
    0.23
    0.14
    0.33
    24.60
    paper research
    """

    assert is_numeric_table_like_chunk(text)


def test_formula_like_chunks_are_detected():
    text = """
    R(i, e, alpha) = K ω0
    μ0e
    μ0e + μe
    [
    P(α)+
    H(μ0e/K, ω0) H(μe/K, ω0) -1
    ]
    """

    assert is_formula_like_chunk(text)


def test_formula_like_chunks_with_chinese_intro_are_classified_as_formula():
    text = """
    将孔隙度和粗糙度也纳入模型, 则构成5参数Hapke光度模型[3],
    即
    R(i, e, α) = K ω0
    4
    μ0e
    μ0e + μe
    [
    P(α)+
    H(μ0e/K, ω0) H(μe/K, ω0) -1
    ]
    """

    assert classify_chunk(text) == CONTENT_FORMULA


def test_formula_like_chunks_with_micro_sign_are_classified_as_formula():
    text = """
    将孔隙度和粗糙度也纳入模型, 则构成5参数Hapke光度模型[3],
    即
    R(i, e, α) = Kω0
    4
    µ0e
    µ0e + µe
    [
    P(α)+
    H(µ0e/K, ω0) H(µe/K, ω0) -1
    ]
    """

    assert classify_chunk(text) == CONTENT_FORMULA


def test_retrieve_relevant_chunks_filters_formula_for_research_question():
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

    results = retrieve_relevant_chunks("论文研究问题是什么？", chunks, top_k=2)

    assert all(result.chunk.chunk_id != 2 for result in results)


def test_classify_chunk_labels_common_pdf_noise_types():
    reference_text = "[1] SMITH J, WANG Y, et al. Journal of Planetary Science, 2018. [2] DOE J, et al. Press, 2020."
    metadata_text = "Chinese Academy of Sciences. 国家自然科学基金项目共同资助。Open access article under the CC-BY License."
    numeric_text = "20.56\n15071\n1.27\n0.23\n0.14\n0.33\n24.60"
    body_text = "Abstract. This paper investigates lunar regolith composition using remote sensing observations."

    assert classify_chunk(reference_text) == CONTENT_REFERENCE
    assert classify_chunk(metadata_text) == CONTENT_METADATA
    assert classify_chunk(numeric_text) == CONTENT_NUMERIC_TABLE
    assert classify_chunk(body_text) == CONTENT_BODY


def test_should_include_chunk_keeps_only_body_for_research_question():
    query = "论文研究问题是什么？"
    chunks = [
        TextChunk(chunk_id=1, text="Abstract. This paper investigates lunar regolith composition.", start_char=0, end_char=62),
        TextChunk(chunk_id=2, text="20.56\n15071\n1.27\n0.23\n0.14\n0.33\n24.60", start_char=63, end_char=112),
        TextChunk(chunk_id=3, text="R(i,e,α)=Kω0\nμ0e\nμ0e+μe\n[\nP(α)+\nH(μ0e/K,ω0)-1\n]", start_char=113, end_char=180),
    ]

    assert should_include_chunk(query, chunks[0])
    assert not should_include_chunk(query, chunks[1])
    assert not should_include_chunk(query, chunks[2])


def test_should_include_chunk_allows_formula_for_formula_query():
    chunk = TextChunk(
        chunk_id=1,
        text="R(i,e,α)=Kω0\nμ0e\nμ0e+μe\n[\nP(α)+\nH(μ0e/K,ω0)-1\n]",
        start_char=0,
        end_char=67,
    )

    assert should_include_chunk("Hapke模型公式是什么？", chunk)


def test_fill_with_body_frontmatter_fills_sparse_broad_question_results():
    chunks = [
        TextChunk(chunk_id=1, text="Abstract. This paper investigates lunar soil properties.", start_char=0, end_char=57),
        TextChunk(chunk_id=2, text="Introduction. The study compares photometric models.", start_char=58, end_char=112),
        TextChunk(chunk_id=3, text="20.56\n15071\n1.27\n0.23\n0.14\n0.33", start_char=113, end_char=150),
    ]
    initial_results = [
        RetrievalResult(chunk=chunks[0], score=1.0, matched_terms=["paper"]),
    ]

    results = fill_with_body_frontmatter("论文研究问题是什么？", initial_results, chunks, top_k=3)

    assert [result.chunk.chunk_id for result in results] == [1, 2]


def test_soft_body_candidate_allows_explanatory_text_with_minor_formula():
    text = """
    为了描述月壤表面的光散射特征，本文首先介绍Hapke模型的基本思想。
    该模型用于连接观测几何、反照率和颗粒粗糙度等物理量。
    在模型中会出现 R(i, e, α) = Kω0 这样的表达式，但周围文本主要解释研究背景和方法。
    """

    assert is_soft_body_candidate(text)


def test_soft_body_candidate_rejects_formula_dominated_text():
    text = """
    R(i, e, α) = Kω0
    4
    µ0e
    µ0e + µe
    [
    P(α)+
    H(µ0e/K, ω0) H(µe/K, ω0) -1
    ]
    """

    assert not is_soft_body_candidate(text)
