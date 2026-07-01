# AI Research Assistant

科研文献智能分析与复现 Agent  
RAG Agent for Scientific Literature Analysis & Experiment Planning

> 面向科研论文调研、精读判断和实验复现规划的 RAG Agent 原型。项目支持 PDF 解析、文本切分、论文内容检索、基于 DeepSeek / OpenAI-compatible API 的问答生成、论文结构化总结、实验复现计划生成，以及针对 PDF 噪声的 chunk 类型识别与过滤。

## Features

- **PDF parsing**: extract full text and page-level text from research papers with PyMuPDF.
- **Chunking**: split extracted text into overlapping chunks for retrieval.
- **Retrieval**: support keyword retrieval, local TF-IDF vector retrieval, and hybrid retrieval.
- **Embedding-ready semantic retrieval**: provide a pluggable embedding provider interface, local hashing baseline, optional OpenAI-compatible embedding API provider, and in-memory dense vector search.
- **RAG Q&A**: generate grounded answers from retrieved paper chunks via OpenAI-compatible LLM APIs.
- **Structured summary**: summarize research question, data, method, metrics, conclusions, and reproducibility challenges.
- **Reproduction plan**: generate experiment reproduction goals, data preparation, environment setup, implementation steps, evaluation plan, risks, and TODO checklist.
- **PDF noise filtering**: classify chunks as `body`, `reference`, `metadata`, `numeric_table`, `formula`, or `low_text`, then retrieve only suitable chunk types for each query intent.
- **Page-aware evidence**: keep page-number provenance for chunks and include it in retrieval results and RAG context.
- **Citation-aware answers**: guide RAG answers to cite sources with labels such as `[Chunk 3, Page 2]`.
- **Streamlit caching**: cache PDF parsing and chunking results across page reruns.
- **Testing**: unit tests cover retrieval, chunk classification, prompt construction, LLM client behavior, and summary generation.

## Why This Project

科研调研时常需要快速阅读大量遥感、行星科学和 AI 论文，判断论文是否值得精读或复现，并整理方法、数据、指标和复现步骤。这个项目希望把这些重复流程工具化：

1. 上传论文 PDF
2. 自动解析和切分文本
3. 检索与问题相关的论文片段
4. 基于片段生成可追溯回答
5. 输出结构化论文笔记和后续复现计划

## Current Status

当前版本：**MVP 0.5**

已完成：

- PDF 上传与文本提取
- overlapping chunk 文本切分
- 关键词检索、本地 TF-IDF 向量检索、混合检索
- 可插拔 embedding provider 与语义检索实验模式
- 可选 OpenAI-compatible embedding API 配置
- DeepSeek API / OpenAI-compatible RAG 问答闭环
- 论文结构化总结
- 实验复现计划生成
- chunk 内容类型识别与 PDF 噪声过滤
- chunk 页码来源追踪
- RAG 回答引用格式约束
- PDF 解析与切分缓存
- 50+ unit tests

后续计划：

- 接入 sentence-transformers 或远程 embedding API
- 增加引用跳转和证据高亮
- 优化 Streamlit 页面与截图展示
- 增加工具调用模块，例如遥感影像元数据读取

## Architecture

```text
PDF upload
  -> PyMuPDF text extraction
  -> overlapping chunk splitting
  -> chunk type classification
  -> page-aware evidence tracking
  -> keyword / TF-IDF / semantic / hybrid retrieval
  -> RAG context construction
  -> citation-aware LLM answer / summary / reproduction plan generation
```

核心模块：

```text
src/
├── pdf_parser.py        # PDF text extraction
├── text_splitter.py     # overlapping chunk splitting
├── retriever.py         # keyword retrieval + chunk classification
├── vector_retriever.py  # local TF-IDF vector retrieval
├── embeddings.py        # pluggable embedding provider interface
├── vector_store.py      # in-memory dense vector search
├── semantic_retriever.py # embedding-ready semantic retrieval
├── rag_context.py       # RAG context and prompt construction
├── rag_qa.py            # RAG answer generation
├── llm_client.py        # OpenAI-compatible chat completion client
├── paper_summary.py     # structured paper summary
├── reproduction_plan.py # experiment reproduction plan generation
└── prompts.py           # prompt templates
```

## Chunk Noise Filtering

PDF extraction often introduces non-body text such as references, author affiliations, funding statements, formula fragments, and table residues. This project uses rule-based chunk classification before retrieval:

| Type | Meaning |
|---|---|
| `body` | Main paper content |
| `reference` | Bibliography and citation list |
| `metadata` | Author, affiliation, funding, license, dates |
| `numeric_table` | Numeric table or figure residue |
| `formula` | Equation and formula fragments |
| `low_text` | Very short or low-density layout fragments |

For example, a broad query like “论文研究问题是什么？” retrieves only `body` chunks, while a formula-related query can include `formula` chunks.

## Tech Stack

- Python
- Streamlit
- PyMuPDF
- TF-IDF / cosine similarity
- DeepSeek API or other OpenAI-compatible chat completion APIs
- pytest

## Quick Start

```powershell
cd ai-research-assistant
python -m pip install -r requirements.txt
streamlit run app.py
```

## LLM Configuration

The app works without an API key for PDF parsing, chunking, and retrieval. To enable RAG answers, structured summaries, and reproduction plans, set an OpenAI-compatible API configuration.

DeepSeek example:

```powershell
$env:DEEPSEEK_API_KEY="your_deepseek_api_key"
$env:DEEPSEEK_BASE_URL="https://api.deepseek.com"
$env:DEEPSEEK_MODEL="deepseek-v4-flash"
python -m streamlit run app.py
```

OpenAI example:

```powershell
$env:LLM_API_KEY="your_openai_api_key"
$env:LLM_BASE_URL="https://api.openai.com/v1"
$env:LLM_MODEL="gpt-4o-mini"
python -m streamlit run app.py
```

Do not commit API keys or `.env` files.

## Embedding Configuration

The semantic retrieval mode works locally by default with a deterministic hashing baseline, so it does not require network access or an API key.

To explicitly enable an OpenAI-compatible embedding API, set:

```powershell
$env:EMBEDDING_API_KEY="your_embedding_api_key"
$env:EMBEDDING_BASE_URL="https://api.openai.com/v1"
$env:EMBEDDING_MODEL="text-embedding-3-small"
python -m streamlit run app.py
```

If `EMBEDDING_API_KEY` or `EMBEDDING_MODEL` is not set, the app falls back to the local hashing provider.

## Tests

```powershell
python -m pytest
```

Current local status:

```text
67 tests passed locally
```

## Project Notes

This is a portfolio-oriented AI Agent project. It is designed to demonstrate the core engineering path of a research-paper RAG system:

- document parsing
- chunking
- retrieval
- embedding-ready semantic retrieval
- optional OpenAI-compatible embedding API provider
- context construction
- grounded LLM generation
- structured paper summarization
- reproduction planning
- result traceability
- page-aware evidence tracking
- citation-aware RAG answers
- Streamlit parsing/chunking cache
- PDF noise handling

The current TF-IDF vector retrieval is a lightweight local baseline. It can be upgraded to embedding retrieval with sentence-transformers, Chroma, FAISS, or remote embedding APIs.

## Known Limitations

- **Semantic retrieval is still limited**: TF-IDF works as a transparent local baseline, but it cannot fully solve synonym matching, paraphrased questions, or Chinese queries over English papers.
- **PDF layout noise remains challenging**: rule-based filtering reduces references, metadata, tables, and formulas, but complex multi-column layouts may still produce imperfect chunks.
- **Citation is chunk/page-level only**: current answers can cite chunk IDs and source pages, but do not yet highlight exact evidence sentences.
- **No persistent vector index yet**: retrieval is rebuilt in memory for each uploaded paper; this is fine for MVP demos, but not ideal for a paper library.
- **LLM output still needs user review**: prompts restrict answers to retrieved context, but generated summaries and reproduction plans should be checked before being used in real research.

## Roadmap

| Stage | Goal | Status |
|---|---|---|
| MVP 0.1 | PDF upload, text extraction, page preview, TXT download | Done |
| MVP 0.2 | Text chunking and keyword retrieval | Done |
| MVP 0.3 | OpenAI-compatible LLM client and RAG Q&A | Done |
| MVP 0.4 | TF-IDF vector retrieval and hybrid retrieval | Done |
| MVP 0.5 | Structured summary, reproduction plan, PDF noise filtering | Done |
| MVP 0.5+ | Page-aware evidence, citation-aware prompts, Streamlit caching | Done |
| MVP 0.6 | Pluggable embedding provider, semantic retrieval baseline, optional embedding API provider | In progress |
| MVP 0.7 | Evidence sentence highlighting and citation navigation | Planned |
| MVP 0.8 | Paper library mode and persistent vector index | Planned |

See [docs/embedding_and_llm_plan.md](docs/embedding_and_llm_plan.md) for the retrieval and LLM upgrade plan.

## Resume Highlights

- Built an end-to-end RAG Agent prototype for scientific paper analysis, covering PDF parsing, chunking, retrieval, context construction, LLM-based Q&A, structured summarization, and reproduction planning.
- Implemented keyword retrieval, local TF-IDF vector retrieval, and hybrid retrieval as a lightweight baseline before introducing external embedding services.
- Added an embedding-ready semantic retrieval layer with provider abstraction and in-memory dense vector search.
- Added an optional OpenAI-compatible embedding provider while keeping local retrieval available without API keys.
- Designed chunk-level content classification and noise filtering for PDF artifacts, including references, metadata, numeric tables, formulas, and low-text fragments.
- Added page-number provenance for retrieved chunks so answers can be traced back to source pages.
- Added citation-aware RAG context and prompt rules to encourage source-backed answers.
- Integrated OpenAI-compatible LLM APIs with environment-variable based configuration, supporting DeepSeek and OpenAI-style providers without hardcoding API keys.
- Added unit tests for retrieval, chunk classification, prompt construction, LLM client configuration, paper summarization, and reproduction-plan generation.
