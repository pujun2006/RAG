BasicPrinciple_textEmbedding.py代码实现了一个**基于向量数据库的语义检索原型**：它先用 `Sentence-BERT` 将文本转换为稠密向量（Embedding），再用 `FAISS` 建立向量索引，最后输入查询句，找出语义上最接近的文档。

---

### 一、 核心组件与执行流程

整个流程分为 **离线建库（或向量化）** 与 **在线检索** 两部分：

```text
文档列表 documents ──▶ SentenceTransformer.encode() ──▶ doc_embeddings (N × 384)
                                                              │
                                                              ▼
                                                      faiss.IndexFlatL2
                                                              ▲
查询句 query_text ──▶ SentenceTransformer.encode() ──▶ query_embedding (1 × 384)
                                                              │
                                                              ▼
                                                  index.search(top_k=3) ──▶ 返回最相似文本与距离

```

---

### 二、 逐段代码解析

#### 1. 导入依赖库

```python
from sentence_transformers import SentenceTransformer
import faiss

```

* **`SentenceTransformer`**：封装了基于 Transformer 的句向量编码模型，能直接把句子或段落编码为固定长度的向量，而不是只输出单个词元（Token）向量。
* **`faiss`**：Meta 开源的高效向量相似性搜索与聚类库，适合在大规模向量集合中做快速最近邻检索。

#### 2. 加载嵌入模型与准备文档

```python
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

documents = [
    "Artificial intelligence is used to simulate human intelligence in machines.",
    "Deep learning involves layers of neural networks.",
    "Natural language processing helps computers interpret and generate human language.",
    "Machine learning allows systems to improve with experience.",
    "Data science focuses on extracting knowledge from data.",
]

```

* **`all-MiniLM-L6-v2`**：轻量级英文句向量模型（6 层 MiniLM 结构），推理速度快、体积小，输出向量维度为 **384**，适合入门、原型验证或对延迟敏感的场景。
* **`documents`**：待检索的知识库文本集合。实际工程中通常来自数据库、PDF/Markdown 切片或网页语料，且数量会远大于示例中的 5 条。

#### 3. 生成文档向量并构建 FAISS 索引

```python
doc_embeddings = model.encode(documents)

dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

```

* **`model.encode(documents)`**：批量计算每篇文档的语义向量。`doc_embeddings` 的形状为 `(文档数, 384)`，数据类型通常为 `float32`。
* **`dimension = doc_embeddings.shape[1]`**：动态获取向量维度（此处为 `384`），确保索引维度与模型输出严格一致。
* **`faiss.IndexFlatL2(dimension)`**：创建精确暴力搜索（Flat）索引，使用 **L2 距离（欧氏距离平方）** 衡量向量间差异。
* **距离越小（越接近 `0`）**，说明两个向量在空间中越近，语义越相似。
* `IndexFlatL2` 不做压缩或近似剪枝，召回率最高，但数据量很大时检索耗时随规模线性增长。


* **`index.add(doc_embeddings)`**：将所有文档向量存入索引，FAISS 会按插入顺序为它们分配从 `0` 开始的内部整数 ID（`0, 1, 2, ...`）。

#### 4. 定义语义检索函数

```python
def search_faiss(query_text, top_k=3):
    query_embedding = model.encode([query_text])
    distances, indices = index.search(query_embedding, top_k)
    results = [(documents[i], distances[0][j]) for j, i in enumerate(indices[0])]
    return results

```

* **`model.encode([query_text])`**：注意这里传入的是列表 `[query_text]`，使输出保持二维形状 `(1, 384)`，符合 `index.search` 的批处理输入要求。
* **`index.search(query_embedding, top_k)`**：返回两个二维数组（形状均为 `(查询数, top_k)`，此处为 `(1, 3)`）：
* `distances`：对应每个候选结果与查询向量的 L2 距离。
* `indices`：对应候选结果在 `documents` 中的下标索引（若未找到足够结果可能返回 `-1`）。


* **结果组装**：通过 `enumerate(indices[0])` 遍历前 `top_k` 个匹配项，把下标 `i` 映射回原始文本 `documents[i]`，并绑定对应的距离 `distances[0][j]`。

#### 5. 执行测试查询与输出

```python
query_text = "How does artificial intelligence work?"
results = search_faiss(query_text)

print("查询文本:", query_text)
print("\n检索到的相关文本:")
for result, distance in results:
    print(f"文本: {result}, 距离: {distance:.4f}")

```

* 用 `"How does artificial intelligence work?"` 进行检索时，即使字面上没有完全重合的词，模型也能通过语义匹配把关于人工智能、机器学习、深度学习等最相关的句子排在前面，并将距离格式化保留 4 位小数输出。

---

### 三、 运行结果
<img width="1071" height="175" alt="5d9a2727-4ffc-4731-82f8-71a40546446b" src="https://github.com/user-attachments/assets/da7aac14-a872-4c4a-b9f4-3ff69c95fd2f" />

---
### 四、 潜在细节与工程改进方向

1. **余弦相似度 vs. L2 距离：**
如果希望按**余弦相似度**检索，通常先对向量做 L2 归一化（`normalize_embeddings=True` 或 `faiss.normalize_L2`），再使用 `faiss.IndexFlatIP`（内积），此时归一化后的内积即等于余弦相似度（越大越相似）。
2. **数据规模变大时的索引选型：**
当文档量达到数十万甚至数百万级时，`IndexFlatL2` 的全量扫描会变慢，可考虑 `IndexIVFFlat`（倒排索引）或 `IndexHNSWFlat`（图索引）在检索速度与召回精度之间做折中。
3. **生产环境的持久化与元数据管理：**
内存中的 `index` 和 `documents` 列表在进程结束后会丢失。实际应用中通常使用 `faiss.write_index` / `faiss.read_index` 保存索引，并将文档原文、来源链接、权限标签等元数据存入外部存储或向量数据库。
4. **中文与多语言支持：**
`all-MiniLM-L6-v2` 主要面向英文；若处理中文或多语言文本，应替换为对应的中文或跨语言 Sentence-BERT 模型，否则语义匹配效果会明显下降。
