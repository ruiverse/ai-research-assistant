# Embedding and LLM Integration Plan

本文档记录 AI Research Assistant 从 MVP 0.2 继续升级到向量检索和 RAG 问答的实现方案。

## 当前状态

MVP 0.4 已完成：

- PDF 文本解析
- 文本切分
- 关键词检索
- 本地 TF-IDF 向量检索
- 混合检索
- 检索片段展示
- RAG context / prompt 组装
- OpenAI-compatible LLM API 调用
- 基于召回片段生成 RAG 回答
- 论文结构化总结

当前系统已经具备 RAG 闭环，并加入了一个不依赖外部服务的本地向量检索 baseline。后续仍可接入真正的 Embedding API 或本地 embedding 模型，以提升同义表达、跨语言提问和语义相关内容的召回质量。

## 6月22日：Embedding / 向量检索

目标：把 `retrieve_relevant_chunks` 扩展为可替换的检索层，支持语义检索。当前已完成本地 TF-IDF 向量检索 baseline。

建议新增模块：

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
- 隐藏具体 Embedding provider

建议接口：

```python
def embed_texts(texts: list[str]) -> list[list[float]]:
    ...
```

后续可选实现：

- 本地 sentence-transformers
- OpenAI-compatible Embedding API
- 其他国产或开源 Embedding 服务

### vector_store.py

职责：

- 保存 chunk 和对应向量
- 支持 query vector 相似度搜索

MVP 阶段可以先用内存列表 + cosine similarity，不必马上引入 Chroma / FAISS。

建议接口：

```python
def build_vector_index(chunks: list[TextChunk]) -> VectorIndex:
    ...

def search_vector_index(query: str, index: VectorIndex, top_k: int = 5) -> list[RetrievalResult]:
    ...
```

### semantic_retriever.py

职责：

- 对外提供语义检索入口
- 返回格式复用 `RetrievalResult`
- 让 Streamlit 页面不用关心底层是关键词检索还是向量检索

建议先做检索模式切换：

- `关键词检索`
- `向量检索`
- `混合检索`

## 6月23日：LLM API / RAG 问答

目标：基于检索片段生成带依据的论文问答。该部分已在 MVP 0.3 完成基础版本。

已新增模块：

```text
src/
├── llm_client.py
└── rag_qa.py
```

### llm_client.py

职责：

- 读取环境变量中的 API key / base url / model
- 封装一次 LLM 调用
- 保持页面和业务逻辑不直接接触 API 细节

建议环境变量：

```powershell
$env:LLM_API_KEY="..."
$env:LLM_BASE_URL="..."
$env:LLM_MODEL="..."
```

### rag_qa.py

职责：

- 接收用户问题和检索结果
- 调用 `build_rag_prompt`
- 调用 `llm_client`
- 返回回答文本

建议接口：

```python
def answer_question(question: str, retrieved_results: list[RetrievalResult]) -> str:
    ...
```

## 页面交互建议

在 Streamlit 中增加一个检索模式选择：

```text
检索模式：[关键词检索] [向量检索] [混合检索]
```

RAG 问答区建议拆成两层：

1. 检索依据：显示 top-k chunks
2. AI 回答：显示 LLM 基于 chunks 生成的回答

这样用户能看到“回答来自哪些论文片段”，也更符合科研工具对可追溯性的要求。

## 风险点

- PDF 抽取文本可能出现断行、参考文献噪声和页眉页脚噪声
- 长论文 chunks 较多时，内存向量检索会变慢
- LLM 可能根据片段外知识补全，需要在 prompt 中严格限制
- API key 不能写入代码或 README
- 如果使用在线 API，需要在作品集说明中明确当前 Demo 的本地 / 在线边界

## 推荐推进顺序

1. 保留关键词检索作为 baseline
2. 新增内存版向量检索
3. 在页面加检索模式切换
4. 显示回答引用的 chunk 编号
5. 再考虑 Chroma / FAISS 持久化
