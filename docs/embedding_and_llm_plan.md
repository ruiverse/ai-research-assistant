# Retrieval and LLM Upgrade Plan

本文档记录 AI Research Assistant 的检索、RAG 问答和后续 embedding 升级方案。

## Current Status

当前版本：MVP 0.5+

已完成：

- PDF 文本解析与分页文本提取
- overlapping chunk 切分
- chunk 页码来源追踪
- 关键词检索
- 本地 TF-IDF 向量检索
- 混合检索
- chunk 内容类型识别与 PDF 噪声过滤
- RAG context / prompt 构造
- OpenAI-compatible LLM API 调用
- 基于召回片段生成 RAG 回答
- RAG 回答引用格式约束，例如 `[Chunk 3, Page 2]`
- 论文结构化总结
- 实验复现计划生成
- Streamlit PDF 解析与切分缓存
- 可插拔 embedding provider 接口
- 可选 OpenAI-compatible embedding API provider
- 内存 dense vector index
- 语义检索实验模式
- 50+ 单元测试

当前系统已经具备端到端 RAG 闭环，并加入了不依赖外部服务的 TF-IDF baseline、本地 hashing embedding baseline，以及可选 OpenAI-compatible embedding API provider。下一步重点是补充本地 sentence-transformers provider 或持久化向量索引，同时继续保留关键词检索作为可解释 baseline。

## Why Keep TF-IDF

TF-IDF 并不是最终方案，但适合 MVP 阶段：

- 不依赖外部模型和 API key
- 成本低，适合本地 demo
- 可解释，便于调试召回结果
- 测试稳定，不受远程模型波动影响
- 可以作为 embedding 检索的 fallback

局限：

- 对同义表达不敏感
- 中文问题检索英文论文需要手写 query expansion
- 难以理解语义相近但词面不同的片段
- 对长文本和跨段落推理支持有限

## MVP 0.6: Embedding Retrieval

目标：新增可替换的语义检索能力，同时保持检索接口稳定。

已新增模块：

```text
src/
├── embeddings.py
├── vector_store.py
└── semantic_retriever.py
```

### embeddings.py

职责：

- 输入文本列表
- 返回向量列表
- 隐藏具体 embedding provider
- 支持本地模型或远程 API 的替换

建议接口：

```python
def embed_texts(texts: list[str], provider: EmbeddingProvider) -> list[list[float]]:
    ...
```

可选实现：

- 当前默认：本地 deterministic hashing provider
- 本地 `sentence-transformers`
- OpenAI-compatible embedding API（Done）
- DeepSeek 或其他国产 embedding 服务
- 轻量 mock embedding，用于单元测试

### vector_store.py

职责：

- 保存 chunk 和对应向量
- 支持 query vector 相似度搜索
- 返回统一的 `RetrievalResult`

MVP 阶段可以先用内存列表 + cosine similarity，不必马上引入 Chroma / FAISS。

建议接口：

```python
def build_vector_index(chunks: list[TextChunk], vectors: list[list[float]]) -> VectorIndex:
    ...

def search_vector_index(
    query_vector: list[float],
    index: VectorIndex,
    top_k: int = 5,
) -> list[RetrievalResult]:
    ...
```

### semantic_retriever.py

职责：

- 对外提供语义检索入口
- 复用 chunk 噪声过滤策略
- 返回格式复用 `RetrievalResult`
- 让 Streamlit 页面不用关心底层是 TF-IDF、embedding API 还是本地模型

建议接口：

```python
def retrieve_semantic_chunks(
    query: str,
    chunks: list[TextChunk],
    top_k: int = 5,
) -> list[RetrievalResult]:
    ...
```

## MVP 0.7: Evidence Navigation

目标：让 RAG 回答不只引用 chunk/page，还能定位到更细粒度的证据句。

计划：

- 对召回 chunk 做 sentence-level splitting
- 在 RAG context 中加入 evidence sentence 编号
- 要求 LLM 在回答中引用 `[Chunk 3, Page 2, Evidence 1]`
- UI 中将证据句高亮展示
- 后续可增加点击引用跳转到对应 chunk

## MVP 0.8: Paper Library Mode

目标：从“单篇论文分析工具”升级为“小型论文库助手”。

计划：

- 支持多篇论文上传
- 保存论文元信息，例如标题、年份、文件名、页数
- 为每篇论文构建持久化向量索引
- 支持跨论文检索和对比问答
- 支持导出 Markdown 论文笔记

## RAG Safety Rules

当前 prompt 需要长期保留这些约束：

- 只基于给定论文片段回答
- 片段不足时明确说明无法回答
- 关键结论必须带来源引用
- 不把模型常识伪装成论文结论
- 对复现计划中的不确定内容标注“需要进一步确认”

## Risks

- PDF 抽取文本可能出现断行、页眉页脚、双栏顺序错乱
- 参考文献、基金信息、作者单位和公式残留可能污染检索结果
- 中文问题检索英文论文时，TF-IDF 仍依赖 query expansion
- LLM 可能补全片段外信息，需要 prompt 和 UI 双重约束
- 在线 embedding 或 LLM API 需要用户自己配置 key，不能写入仓库

## Recommended Next Steps

1. 保留 TF-IDF 和关键词检索作为 baseline
2. 新增 embedding provider 抽象（Done）
3. 先实现内存版 embedding vector index（Done）
4. 在页面增加“语义检索实验”模式（Done）
5. 为 embedding 检索补 mock-based unit tests（Done）
6. 接入远程 OpenAI-compatible embedding API（Done）
7. 接入可选本地 sentence-transformers provider
8. 再评估是否引入 Chroma / FAISS 持久化
