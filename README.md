# ConFilter-RAG

在 noisy retrieval 场景下，提高 RAG 的鲁棒性。

RAG 在实际使用中，检索到的上下文并不总是干净的。当知识库中存在噪声、错误信息或语义相近但事实错误的文档时，LLM 会被误导，导致回答准确率下降。**ConFilter-RAG** 通过在 Retrieve 和 Generate 之间插入一个 **Context Filter** 层，将不可靠的上下文过滤掉，从而提升最终回答的质量。

## 架构

```
Query → Retriever → [Context Filter] → Generator → Answer
                         ↑
              Score / LLM / Hybrid 策略
```

### 核心模块

| 模块 | 职责 |
|------|------|
| `retriever` | 向量检索（提供 `InMemoryRetriever`，可扩展 FAISS / Milvus） |
| `filter` | 上下文过滤，支持三种策略：**SCORE**（阈值）、**LLM**（模型判断）、**HYBRID** |
| `generator` | 基于过滤后上下文生成最终回答 |
| `pipeline` | 串联 Retrieve → Filter → Generate 的主流程 |

## 安装

```bash
pip install -e ".[dev]"
```

## 快速开始

```python
from openai import OpenAI
from confilter import ConFilterPipeline, ContextFilter, FilterStrategy, InMemoryRetriever
from confilter.generator import Generator

client = OpenAI()

retriever = InMemoryRetriever(client=client)
retriever.add_documents(["Python was created by Guido van Rossum in 1991.", ...])

filter = ContextFilter(strategy=FilterStrategy.SCORE, score_threshold=0.5)
generator = Generator(client=MyChat(client))  # 任何满足 .chat() 接口的对象

pipeline = ConFilterPipeline(retriever=retriever, filter=filter, generator=generator)
result = pipeline.run("Who created Python?")
print(result.answer)
```

详见 `examples/basic_usage.py`。

## 过滤策略

| 策略 | 说明 | 需要 LLM |
|------|------|----------|
| `SCORE` | 纯向量相似度阈值，低于阈值直接丢弃 | ❌ |
| `LLM` | 每个 chunk 都经过 LLM 判断是否相关 | ✅ |
| `HYBRID` | 先用 score 过滤，低分 chunk 再用 LLM 二次判断 | ✅（仅低分时调用） |

## 测试

```bash
pytest
```

## License

MIT
