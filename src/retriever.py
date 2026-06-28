from __future__ import annotations

import re
from dataclasses import dataclass

from src.text_splitter import TextChunk


_LATIN_TERM_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?%?")
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_REFERENCE_MARKER_RE = re.compile(r"(^|\n)\s*(\[\d+\]|\d+\.|[A-Z][A-Z\-]+,\s+[A-Z])")
_INLINE_REFERENCE_MARKER_RE = re.compile(r"\[\d+\]")
_CHINESE_QUERY_EXPANSIONS = {
    "论文": ["paper", "research", "study"],
    "研究问题": ["research", "question", "problem", "objective", "aim", "purpose", "address"],
    "主要": ["main", "primary", "central", "key"],
    "讨论": ["discuss", "discussion", "address", "focus"],
    "问题": ["problem", "question", "issue", "challenge"],
    "主题": ["topic", "theme", "focus"],
    "研究": ["research", "study", "investigate"],
    "方法": ["method", "approach", "technique", "model"],
    "模型": ["model", "method", "approach"],
    "数据": ["data", "dataset", "datasets"],
    "数据集": ["dataset", "datasets", "data"],
    "指标": ["metric", "metrics", "evaluation", "score"],
    "结果": ["result", "results", "finding", "findings"],
    "结论": ["conclusion", "conclusions", "finding", "findings"],
    "挑战": ["challenge", "challenges", "limitation", "limitations"],
    "应用": ["application", "applications", "use", "using"],
    "人工智能": ["artificial", "intelligence", "ai"],
    "地球科学": ["geoscience", "earth", "science"],
    "遥感": ["remote", "sensing"],
    "复现": ["reproduce", "reproducibility", "replication"],
}


@dataclass(frozen=True)
class RetrievalResult:
    chunk: TextChunk
    score: float
    matched_terms: list[str]


CONTENT_BODY = "body"
CONTENT_REFERENCE = "reference"
CONTENT_METADATA = "metadata"
CONTENT_NUMERIC_TABLE = "numeric_table"
CONTENT_FORMULA = "formula"
CONTENT_LOW_TEXT = "low_text"


def tokenize(text: str) -> list[str]:
    """Tokenize English technical terms and Chinese query spans for lightweight search."""

    lowered = text.lower()
    terms = _LATIN_TERM_RE.findall(lowered)

    for span in _CJK_RE.findall(lowered):
        terms.append(span)
        if len(span) > 2:
            terms.extend(span[index : index + 2] for index in range(len(span) - 1))

    seen: set[str] = set()
    unique_terms: list[str] = []
    for term in terms:
        if term not in seen:
            unique_terms.append(term)
            seen.add(term)

    return unique_terms


def expand_query_terms(query: str, terms: list[str]) -> list[str]:
    expanded_terms = list(terms)

    for chinese_term, english_terms in _CHINESE_QUERY_EXPANSIONS.items():
        if chinese_term in query:
            expanded_terms.extend(english_terms)

    seen: set[str] = set()
    unique_terms: list[str] = []
    for term in expanded_terms:
        if term not in seen:
            unique_terms.append(term)
            seen.add(term)

    return unique_terms


def _fallback_results(chunks: list[TextChunk], top_k: int) -> list[RetrievalResult]:
    usable_chunks = [
        chunk
        for chunk in chunks
        if classify_chunk(chunk.text) == CONTENT_BODY
    ]
    fallback_chunks = usable_chunks or chunks
    return [
        RetrievalResult(
            chunk=chunk,
            score=0.1,
            matched_terms=["fallback:first_chunks"],
        )
        for chunk in fallback_chunks[:top_k]
    ]


def is_reference_like_chunk(text: str) -> bool:
    """Detect chunks dominated by bibliography/reference-list content."""

    lowered = text.lower()
    first_lines = "\n".join(line.strip().lower() for line in text.splitlines()[:4])
    if "references" in first_lines or "bibliography" in first_lines:
        return True

    year_count = len(_YEAR_RE.findall(text))
    marker_count = len(_REFERENCE_MARKER_RE.findall(text)) + len(_INLINE_REFERENCE_MARKER_RE.findall(text))
    et_al_count = lowered.count(" et al")
    journal_signals = sum(
        lowered.count(signal)
        for signal in (
            "journal of",
            "proceedings",
            "conference",
            "press",
            "vol.",
            "doi",
        )
    )

    return (marker_count >= 2 and et_al_count >= 2) or (year_count >= 3 and (marker_count >= 2 or et_al_count >= 2)) or (
        year_count >= 4 and journal_signals >= 2
    )


def is_metadata_like_chunk(text: str) -> bool:
    """Detect chunks dominated by affiliations, funding, dates, or license metadata."""

    lowered = text.lower()
    signals = (
        "fund",
        "funding",
        "foundation",
        "grant",
        "supported by",
        "acknowledgement",
        "acknowledgment",
        "received",
        "revised",
        "accepted",
        "open access",
        "license",
        "creative commons",
        "cc-by",
        "copyright",
        "corresponding author",
        "email",
        "affiliation",
        "academy of sciences",
        "university",
        "institute",
        "center for",
        "national natural science foundation",
    )
    chinese_signals = (
        "基金",
        "资助",
        "专项",
        "项目",
        "收稿",
        "修回",
        "录用",
        "作者",
        "通讯",
        "单位",
        "科学院",
        "研究所",
        "开放获取",
        "许可",
    )
    signal_count = sum(1 for signal in signals if signal in lowered)
    signal_count += sum(1 for signal in chinese_signals if signal in text)

    return signal_count >= 2


def is_numeric_table_like_chunk(text: str) -> bool:
    """Detect chunks dominated by standalone numbers or table residue."""

    stripped_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(stripped_lines) < 4:
        return False

    numeric_line_count = sum(1 for line in stripped_lines if _NUMBER_RE.fullmatch(line))
    longest_numeric_run = _longest_numeric_line_run(stripped_lines)
    number_count = len(_NUMBER_RE.findall(text))
    text_terms = tokenize(text)
    alphabetic_terms = [term for term in text_terms if any(char.isalpha() for char in term)]
    cjk_count = len(_CJK_RE.findall(text))

    numeric_line_ratio = numeric_line_count / len(stripped_lines)
    numeric_density = number_count / max(len(text_terms), 1)

    digit_count = sum(char.isdigit() for char in text)
    letter_count = sum(char.isalpha() for char in text)
    digit_ratio = digit_count / max(len(text.strip()), 1)

    return (
        longest_numeric_run >= 5
    ) or (
        numeric_line_ratio >= 0.5 and len(alphabetic_terms) <= 6 and cjk_count <= 1
    ) or (
        number_count >= 8 and numeric_density >= 0.5 and len(alphabetic_terms) <= 8
    ) or (
        digit_ratio >= 0.35 and digit_count > letter_count * 2
    )


def is_formula_like_chunk(text: str) -> bool:
    """Detect chunks dominated by equations or formula extraction residue."""

    stripped_lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(stripped_lines) < 4:
        return False

    formula_chars = set("=+-*/^_[]{}()<>|∑∫√≈≤≥≠αβγδθλμσωπµ")
    greek_chars = set("αβγδθλμσωπµ")
    formula_line_count = 0
    short_symbol_line_count = 0

    for line in stripped_lines:
        symbol_count = sum(1 for char in line if char in formula_chars)
        greek_count = sum(1 for char in line if char in greek_chars)
        digit_count = sum(char.isdigit() for char in line)
        alpha_count = sum(char.isalpha() for char in line)
        if symbol_count >= 2 or greek_count >= 1 or (symbol_count >= 1 and digit_count >= 1):
            formula_line_count += 1
        no_space_line = " " not in line and len(line) <= 24
        if len(line) <= 18 and (symbol_count >= 1 or greek_count >= 1 or digit_count >= 1) and alpha_count <= 10:
            short_symbol_line_count += 1
        elif no_space_line and (symbol_count >= 1 or greek_count >= 1) and alpha_count <= 14:
            short_symbol_line_count += 1

    formula_line_ratio = formula_line_count / len(stripped_lines)
    short_symbol_ratio = short_symbol_line_count / len(stripped_lines)

    return formula_line_ratio >= 0.28 or short_symbol_ratio >= 0.38


def _longest_numeric_line_run(lines: list[str]) -> int:
    longest_run = 0
    current_run = 0

    for line in lines:
        if _NUMBER_RE.fullmatch(line):
            current_run += 1
            longest_run = max(longest_run, current_run)
        else:
            current_run = 0

    return longest_run


def is_low_text_density_chunk(text: str) -> bool:
    """Detect chunks that are mostly numbers, symbols, or layout fragments."""

    stripped = text.strip()
    if not stripped:
        return True

    terms = tokenize(stripped)
    meaningful_terms = [
        term
        for term in terms
        if len(term) >= 3 and any(char.isalpha() for char in term)
    ]
    cjk_chars = sum(1 for char in stripped if "\u4e00" <= char <= "\u9fff")
    digit_count = sum(char.isdigit() for char in stripped)
    letter_count = sum(char.isalpha() for char in stripped)
    punctuation_or_space_count = sum(not char.isalnum() for char in stripped)

    if len(stripped) < 80 and len(meaningful_terms) <= 3 and cjk_chars < 12:
        return True
    if digit_count >= 20 and digit_count > (letter_count + cjk_chars) * 1.5:
        return True
    if punctuation_or_space_count / max(len(stripped), 1) > 0.55 and len(meaningful_terms) <= 5:
        return True

    return False


def should_filter_conceptual_noise(query: str) -> bool:
    lowered_query = query.lower()
    conceptual_signals = (
        "研究问题",
        "主要讨论",
        "主要问题",
        "核心问题",
        "主题",
        "目的",
        "方法",
        "结论",
        "创新",
        "贡献",
        "背景",
        "意义",
        "research question",
        "main topic",
        "objective",
        "purpose",
        "method",
        "conclusion",
        "contribution",
    )
    return any(signal in query or signal in lowered_query for signal in conceptual_signals)


def is_noise_like_chunk(text: str) -> bool:
    return classify_chunk(text) != CONTENT_BODY


def classify_chunk(text: str) -> str:
    """Classify extracted PDF chunk text so retrieval can skip non-body noise."""

    if is_reference_like_chunk(text):
        return CONTENT_REFERENCE
    if is_metadata_like_chunk(text):
        return CONTENT_METADATA
    if is_numeric_table_like_chunk(text):
        return CONTENT_NUMERIC_TABLE
    if is_formula_like_chunk(text):
        return CONTENT_FORMULA
    if is_low_text_density_chunk(text):
        return CONTENT_LOW_TEXT
    return CONTENT_BODY


def is_broad_research_question(query: str) -> bool:
    lowered_query = query.lower()
    return any(
        signal in query
        for signal in ("研究问题", "主要讨论", "主要问题", "核心问题", "主题")
    ) or any(signal in lowered_query for signal in ("research question", "main topic", "objective"))


def should_filter_numeric_chunks(query: str) -> bool:
    lowered_query = query.lower()
    numeric_query_signals = (
        "指标",
        "结果",
        "数值",
        "数据",
        "精度",
        "分数",
        "准确率",
        "召回率",
        "表格",
        "实验",
        "metric",
        "metrics",
        "result",
        "results",
        "score",
        "accuracy",
        "f1",
        "table",
        "experiment",
    )
    return not any(signal in lowered_query or signal in query for signal in numeric_query_signals)


def should_filter_formula_chunks(query: str) -> bool:
    lowered_query = query.lower()
    formula_query_signals = (
        "公式",
        "方程",
        "模型",
        "参数",
        "推导",
        "计算",
        "formula",
        "equation",
        "model",
        "parameter",
        "derive",
        "calculate",
    )
    return not any(signal in lowered_query or signal in query for signal in formula_query_signals)


def allowed_content_types_for_query(query: str) -> set[str]:
    """Return chunk content types that should be searched for the query intent."""

    lowered_query = query.lower()

    if any(signal in query or signal in lowered_query for signal in ("参考文献", "引用", "reference", "citation")):
        return {CONTENT_BODY, CONTENT_REFERENCE}

    if any(
        signal in query or signal in lowered_query
        for signal in ("基金", "资助", "作者", "单位", "license", "funding", "author", "affiliation")
    ):
        return {CONTENT_BODY, CONTENT_METADATA}

    if not should_filter_formula_chunks(query):
        return {CONTENT_BODY, CONTENT_FORMULA}

    if not should_filter_numeric_chunks(query):
        return {CONTENT_BODY, CONTENT_NUMERIC_TABLE}

    if should_filter_conceptual_noise(query) or is_broad_research_question(query):
        return {CONTENT_BODY}

    return {CONTENT_BODY}


def should_include_chunk(query: str, chunk: TextChunk) -> bool:
    return classify_chunk(chunk.text) in allowed_content_types_for_query(query)


def fill_with_body_frontmatter(
    query: str,
    results: list[RetrievalResult],
    chunks: list[TextChunk],
    top_k: int,
) -> list[RetrievalResult]:
    """For broad paper questions, fill sparse retrieval with early body chunks."""

    if len(results) >= top_k:
        return results[:top_k]
    if not (is_broad_research_question(query) or should_filter_conceptual_noise(query)):
        return results[:top_k]

    existing_chunk_ids = {result.chunk.chunk_id for result in results}
    filled_results = list(results)

    for chunk in chunks:
        if len(filled_results) >= top_k:
            break
        if chunk.chunk_id in existing_chunk_ids:
            continue
        if classify_chunk(chunk.text) != CONTENT_BODY:
            continue

        filled_results.append(
            RetrievalResult(
                chunk=chunk,
                score=0.05,
                matched_terms=["fallback:body_frontmatter"],
            )
        )
        existing_chunk_ids.add(chunk.chunk_id)

    for chunk in chunks:
        if len(filled_results) >= top_k:
            break
        if chunk.chunk_id in existing_chunk_ids:
            continue
        if not is_soft_body_candidate(chunk.text):
            continue

        filled_results.append(
            RetrievalResult(
                chunk=chunk,
                score=0.03,
                matched_terms=["fallback:soft_body"],
            )
        )
        existing_chunk_ids.add(chunk.chunk_id)

    return filled_results[:top_k]


def is_soft_body_candidate(text: str) -> bool:
    """Allow useful explanatory text that the strict classifier may over-filter."""

    if is_reference_like_chunk(text) or is_metadata_like_chunk(text) or is_numeric_table_like_chunk(text):
        return False

    stripped = text.strip()
    cjk_chars = sum(1 for char in stripped if "\u4e00" <= char <= "\u9fff")
    if len(stripped) < 120 and cjk_chars < 30:
        return False

    terms = tokenize(stripped)
    alphabetic_terms = [term for term in terms if any(char.isalpha() for char in term)]
    sentence_like_marks = sum(stripped.count(mark) for mark in (".", "。", ";", "；", ",", "，"))

    if len(alphabetic_terms) + cjk_chars / 2 < 25:
        return False

    formula_lines = [
        line.strip()
        for line in stripped.splitlines()
        if line.strip()
        and (
            any(char in line for char in "=+-*/^_[]{}()<>|∑∫√≈≤≥≠αβγδθλμσωπµ")
            or len(line.strip()) <= 18
        )
    ]
    all_lines = [line for line in stripped.splitlines() if line.strip()]
    if len(formula_lines) / max(len(all_lines), 1) > 0.55:
        return False

    return sentence_like_marks >= 2


def retrieval_quality_multiplier(chunk: TextChunk, query: str) -> float:
    """Down-rank noisy chunks and lightly boost likely paper-frontmatter chunks."""

    content_type = classify_chunk(chunk.text)

    if content_type == CONTENT_REFERENCE:
        return 0.05
    if content_type == CONTENT_METADATA:
        return 0.08
    if content_type == CONTENT_NUMERIC_TABLE:
        return 0.15 if should_filter_numeric_chunks(query) else 0.8
    if content_type == CONTENT_FORMULA:
        return 0.15 if should_filter_formula_chunks(query) else 0.9

    lowered_query = query.lower()
    lowered_text = chunk.text.lower()
    multiplier = 1.0

    broad_question = is_broad_research_question(query)

    if broad_question and chunk.chunk_id <= 5:
        multiplier *= 1.35
    if broad_question and any(signal in lowered_text for signal in ("abstract", "introduction", "objective", "aim", "purpose")):
        multiplier *= 1.2

    return multiplier


def retrieve_relevant_chunks(
    query: str,
    chunks: list[TextChunk],
    top_k: int = 5,
) -> list[RetrievalResult]:
    """Return the highest scoring chunks using simple lexical matching.

    This is the RAG pipeline's retrieval half before embeddings are introduced.
    It intentionally avoids LLM calls so the MVP can run fully locally.
    """

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    query_terms = expand_query_terms(query, tokenize(query))
    if not query_terms or not chunks:
        return []

    results: list[RetrievalResult] = []
    normalized_query = " ".join(query_terms)
    for chunk in chunks:
        if not should_include_chunk(query, chunk):
            continue

        chunk_text = chunk.text.lower()
        chunk_terms = set(tokenize(chunk.text))
        matched_terms = [term for term in query_terms if term in chunk_terms or term in chunk_text]

        if not matched_terms:
            continue

        overlap_score = sum(2.0 for term in matched_terms if term in chunk_terms)
        substring_score = sum(1.0 for term in matched_terms if term in chunk_text)
        phrase_bonus = 3.0 if normalized_query and normalized_query in chunk_text else 0.0
        length_penalty = max(len(chunk.text) / 1200, 1.0)
        score = ((overlap_score + substring_score + phrase_bonus) / length_penalty) * retrieval_quality_multiplier(chunk, query)

        results.append(
            RetrievalResult(
                chunk=chunk,
                score=score,
                matched_terms=matched_terms,
            )
        )

    if not results and _CJK_RE.search(query):
        return _fallback_results(chunks, top_k)

    sorted_results = sorted(results, key=lambda result: (-result.score, result.chunk.chunk_id))
    return fill_with_body_frontmatter(query, sorted_results, chunks, top_k)
