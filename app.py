from __future__ import annotations

import html
from io import BytesIO

import streamlit as st

from src.pdf_parser import extract_pdf_text
from src.paper_summary import summarize_paper
from src.reproduction_plan import generate_reproduction_plan
from src.rag_context import build_rag_context, build_rag_prompt
from src.rag_qa import answer_question
from src.llm_client import LLMConfigError, LLMRequestError, load_llm_config
from src.retriever import classify_chunk, retrieve_relevant_chunks
from src.semantic_retriever import retrieve_semantic_chunks
from src.text_splitter import split_page_texts
from src.vector_retriever import retrieve_hybrid_chunks, retrieve_vector_chunks


st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📄",
    layout="wide",
)

st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 2rem;
        max-width: 1180px;
    }
    .hero {
        padding: 1.15rem 1.25rem;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        background: #fbfdff;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 760;
        line-height: 1.2;
        margin-bottom: 0.35rem;
    }
    .hero-subtitle {
        color: #4b5563;
        font-size: 1rem;
        line-height: 1.65;
        margin-bottom: 0.65rem;
    }
    .chip {
        display: inline-block;
        padding: 0.22rem 0.55rem;
        margin: 0.12rem 0.18rem 0.12rem 0;
        border: 1px solid #dbe4ee;
        border-radius: 999px;
        color: #374151;
        background: #ffffff;
        font-size: 0.78rem;
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 1.1rem 0 0.35rem;
    }
    .muted {
        color: #6b7280;
        font-size: 0.9rem;
    }
    .file-name {
        font-size: 1rem;
        line-height: 1.45;
        word-break: break-word;
        padding: 0.65rem 0.75rem;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        background: #f9fafb;
    }
    .reader-block {
        white-space: pre-wrap;
        line-height: 1.65;
        font-size: 0.96rem;
        padding: 1rem;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        background: #f8fafc;
        max-height: 520px;
        overflow-y: auto;
    }
    .result-card {
        padding: 0.9rem 1rem;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        background: #ffffff;
        margin-bottom: 0.75rem;
    }
    .result-meta {
        color: #6b7280;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .workflow {
        padding: 0.75rem 0.85rem;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        background: #ffffff;
        color: #374151;
        font-size: 0.9rem;
        line-height: 1.65;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_text_block(text: str, max_height: int = 520) -> None:
    safe_text = html.escape(text)
    st.markdown(
        f'<div class="reader-block" style="max-height: {max_height}px;">{safe_text}</div>',
        unsafe_allow_html=True,
    )


cache_data = st.cache_data if hasattr(st, "cache_data") else st.experimental_memo


@cache_data(show_spinner=False)
def parse_and_chunk_pdf(pdf_bytes: bytes):
    """Parse a PDF and cache chunking results across Streamlit reruns."""

    parsed_pdf = extract_pdf_text(BytesIO(pdf_bytes))
    parsed_chunks = split_page_texts(parsed_pdf.pages)
    return parsed_pdf, parsed_chunks


st.sidebar.title("AI Research Assistant")
st.sidebar.caption("MVP 0.5")
st.sidebar.markdown(
    """
    **工作流**

    1. PDF 解析
    2. Overlapping chunk 切分
    3. 噪声片段识别
    4. 关键词 / TF-IDF / 混合检索
    5. RAG 问答、结构化总结、复现计划
    """
)
st.sidebar.markdown("**适合测试的问题**")
st.sidebar.markdown("- 论文研究问题是什么？\n- 使用了什么数据或样本？\n- 方法和模型是什么？\n- 评价指标是什么？\n- 这篇论文如何复现？")

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">AI Research Assistant</div>
        <div class="hero-subtitle">
            科研文献智能分析与复现 Agent。上传论文 PDF 后，系统会完成文本解析、chunk 切分、检索召回、RAG 问答、结构化总结和实验复现计划生成。
        </div>
        <span class="chip">PDF parsing</span>
        <span class="chip">Hybrid retrieval</span>
        <span class="chip">RAG Q&A</span>
        <span class="chip">Paper summary</span>
        <span class="chip">Reproduction plan</span>
        <span class="chip">PDF noise filtering</span>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("上传 PDF 论文", type=["pdf"])

if uploaded_file is None:
    st.info("请先上传一篇 PDF。建议使用遥感、行星科学或 AI 论文作为测试样例。")
    st.stop()

pdf_bytes = uploaded_file.read()

try:
    result, chunks = parse_and_chunk_pdf(pdf_bytes)
except Exception as exc:  # pragma: no cover - Streamlit UI guard
    st.error(f"PDF 解析失败：{exc}")
    st.stop()

st.markdown(
    """
    <div class="workflow">
        当前论文已完成解析和切分。下方可以先查看文档信息与文本预览，再生成结构化总结、复现计划，或在论文内容检索区提出具体问题。
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1, 2])

with left:
    st.subheader("文档信息")
    st.markdown('<div class="muted">文件名</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="file-name">{html.escape(uploaded_file.name)}</div>', unsafe_allow_html=True)

    st.metric("页数", result.page_count)
    st.metric("字符数", f"{len(result.full_text):,}")
    st.metric("文本片段数", len(chunks))

    st.download_button(
        label="下载提取文本",
        data=result.full_text,
        file_name=f"{uploaded_file.name}.txt",
        mime="text/plain",
    )

with right:
    st.subheader("文本预览")
    preview_chars = st.slider("预览字符数", min_value=1000, max_value=12000, value=4000, step=1000)
    render_text_block(result.full_text[:preview_chars], max_height=440)

summary_tab, plan_tab = st.tabs(["论文结构化总结", "实验复现计划"])

with summary_tab:
    summary_chars = st.slider("总结使用字符数", min_value=3000, max_value=20000, value=10000, step=1000)
    if st.button("生成论文结构化总结"):
        try:
            config = load_llm_config()
            with st.spinner("正在生成论文结构化总结..."):
                summary = summarize_paper(result.full_text, config=config, max_chars=summary_chars)
            st.markdown(summary)
        except LLMConfigError as exc:
            st.warning(
                f"{exc}\n\n"
                "请先在启动 Streamlit 的 PowerShell 里设置 `LLM_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`。"
            )
        except LLMRequestError as exc:
            st.error(str(exc))

with plan_tab:
    plan_chars = st.slider("复现计划使用字符数", min_value=3000, max_value=24000, value=12000, step=1000)
    if st.button("生成实验复现计划"):
        try:
            config = load_llm_config()
            with st.spinner("正在生成实验复现计划..."):
                plan = generate_reproduction_plan(result.full_text, config=config, max_chars=plan_chars)
            st.markdown(plan)
        except LLMConfigError as exc:
            st.warning(
                f"{exc}\n\n"
                "请先在启动 Streamlit 的 PowerShell 里设置 `DEEPSEEK_API_KEY` 或其他 OpenAI-compatible API 环境变量。"
            )
        except LLMRequestError as exc:
            st.error(str(exc))

st.subheader("论文内容检索")
search_left, mode_col, search_right = st.columns([2.4, 1.2, 1])

with search_left:
    sample_query = st.selectbox(
        "常用问题",
        options=[
            "自定义问题",
            "论文研究问题是什么？",
            "这篇论文使用了什么数据或样本？",
            "主要方法和模型是什么？",
            "评价指标和实验结果是什么？",
            "这篇论文应该如何复现？",
        ],
    )
    query = st.text_input(
        "输入你想在论文中查找的问题或关键词",
        value="" if sample_query == "自定义问题" else sample_query,
        placeholder="例如：使用了什么数据集？主要方法是什么？evaluation metrics",
    )

with mode_col:
    retrieval_mode = st.selectbox(
        "检索模式",
        options=["混合检索", "关键词检索", "本地向量检索", "语义检索实验"],
        index=0,
    )

with search_right:
    top_k = st.number_input("返回片段数", min_value=1, max_value=10, value=5, step=1)

if query:
    if retrieval_mode == "关键词检索":
        retrieval_results = retrieve_relevant_chunks(query=query, chunks=chunks, top_k=top_k)
    elif retrieval_mode == "本地向量检索":
        retrieval_results = retrieve_vector_chunks(query=query, chunks=chunks, top_k=top_k)
    elif retrieval_mode == "语义检索实验":
        retrieval_results = retrieve_semantic_chunks(query=query, chunks=chunks, top_k=top_k)
    else:
        retrieval_results = retrieve_hybrid_chunks(query=query, chunks=chunks, top_k=top_k)

    if retrieval_results:
        rag_context = build_rag_context(retrieval_results)
        st.caption(f"检索模式：{retrieval_mode}。已召回 {len(retrieval_results)} 个片段，可作为 RAG 回答生成的上下文。上下文长度：{len(rag_context):,} 字符")
        with st.expander("查看 RAG Prompt 预览", expanded=False):
            st.text_area(
                "后续接入 LLM API 时会发送类似下面的 prompt",
                value=build_rag_prompt(query, retrieval_results),
                height=260,
            )

        st.markdown("#### RAG 回答")
        if st.button("生成基于论文片段的回答"):
            try:
                config = load_llm_config()
                with st.spinner("正在调用 LLM 生成回答..."):
                    answer = answer_question(query, retrieval_results, config=config)
                st.markdown(answer)
            except LLMConfigError as exc:
                st.warning(
                    f"{exc}\n\n"
                    "PowerShell 示例：\n\n"
                    "```powershell\n"
                    '$env:LLM_API_KEY=\"你的 API Key\"\n'
                    '$env:LLM_BASE_URL=\"https://api.openai.com/v1\"\n'
                    '$env:LLM_MODEL=\"gpt-4o-mini\"\n'
                    "python -m streamlit run app.py\n"
                    "```"
                )
            except LLMRequestError as exc:
                st.error(str(exc))

        for result_index, item in enumerate(retrieval_results, start=1):
            page_label = (
                "Pages " + ", ".join(str(page) for page in item.chunk.page_numbers)
                if item.chunk.page_numbers
                else "Pages unknown"
            )
            with st.expander(
                f"相关片段 {result_index} · Chunk {item.chunk.chunk_id} · {page_label} · Score {item.score:.2f}",
                expanded=result_index == 1,
            ):
                matched_terms = ", ".join(item.matched_terms)
                content_type = classify_chunk(item.chunk.text)
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-meta">来源：{html.escape(page_label)} · 内容类型：{html.escape(content_type)} · 匹配词项：{html.escape(matched_terms)}</div>
                        <div class="reader-block" style="max-height: 300px;">{html.escape(item.chunk.text)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.warning("没有找到明显相关片段。可以换成论文里的英文术语、方法名、数据集名或指标名再试。")
else:
    st.info("输入问题后，会先用轻量关键词检索返回相关文本片段。当前版本不调用 LLM。")

page_tab, chunk_tab = st.tabs(["分页文本", "文本片段"])

with page_tab:
    selected_page = st.selectbox(
        "选择页码",
        options=list(range(1, result.page_count + 1)),
        index=0,
    )
    st.text_area(
        f"第 {selected_page} 页文本",
        value=result.pages[selected_page - 1].text,
        height=320,
    )

with chunk_tab:
    if chunks:
        selected_chunk_id = st.selectbox(
            "选择文本片段",
            options=[chunk.chunk_id for chunk in chunks],
            index=0,
        )
        selected_chunk = next(chunk for chunk in chunks if chunk.chunk_id == selected_chunk_id)
        selected_pages = (
            ", ".join(str(page) for page in selected_chunk.page_numbers)
            if selected_chunk.page_numbers
            else "未知"
        )
        st.caption(f"页码：{selected_pages} · 字符范围：{selected_chunk.start_char} - {selected_chunk.end_char}")
        render_text_block(selected_chunk.text, max_height=360)
    else:
        st.warning("当前 PDF 没有提取到可切分文本。")
