FAISS.py代码完整演示了**密集向量检索**的核心流程：使用预训练句向量模型把文本编码为稠密向量，经过 **Mean Pooling** 与 **L2 归一化**后写入 **FAISS** 向量索引，最后对用户查询做同样的向量化并检索出最相似的 Top-K 文档。这也是 RAG 系统中“向量召回”环节的最小可运行原型。

---

### 一、 模型加载与文档准备（第 1～2 步）

```python
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

```

* **模型选型**：`all-MiniLM-L6-v2` 是轻量级英文句向量模型，输出 **384 维**稠密向量，兼顾推理速度与语义表征效果，适合本地验证或中小规模检索。
* **组件分工**：`tokenizer` 负责把原始字符串拆分为子词 ID 与注意力掩码；`model` 负责计算上下文隐藏状态。
* **文档库（`documents`）**：包含 5 条示例文本，其中第 2 条直接介绍 FAISS，第 4 条涉及 RAG，可用于观察语义匹配排序。

---

### 二、 带掩码的句向量提取与归一化（第 3～4 步）

#### 1. `get_sentence_embedding(text)`：Mean Pooling 池化

```python
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
with torch.no_grad():
    outputs = model(**inputs)

```

* `return_tensors="pt"` 输出 PyTorch 张量；`truncation=True` 防止超长文本超出模型最大序列长度；`padding=True` 在批量处理时对齐长度。
* `with torch.no_grad()` 关闭梯度计算，降低显存/内存占用并加快推理速度。

随后代码对 `outputs.last_hidden_state`（形状为 `(batch_size, seq_len, hidden_size)`）执行**带掩码的平均池化**：

* `attention_mask.unsqueeze(-1)` 将掩码扩维到与隐藏状态一致，使填充位 `[PAD]` 的权重为 `0`，真实 token 权重为 `1`。
* `torch.sum(token_embeddings * attention_mask, dim=1)` 在序列长度维度上累加有效 token 的向量。
* `torch.clamp(attention_mask.sum(dim=1), min=1e-9)` 统计有效 token 数量，并用 `1e-9` 下限防止除零错误。
* 最终通过 `.detach().numpy()` 脱离计算图并转为 NumPy 数组，供 FAISS 使用。

#### 2. `normalize_vectors(vectors)`：L2 单位化

```python
norms = np.linalg.norm(vectors, axis=1, keepdims=True)
return vectors / np.maximum(norms, 1e-9)

```

* 将每个向量的模长缩放为 `1`（单位向量）。
* 对单位向量计算欧氏距离平方（L2）时，与余弦相似度存在单调对应关系：向量越相似，L2 距离越小（范围落在 `0` 到 `4` 之间，常见归一化后距离越接近 `0` 表示越相似）。

---

### 三、 构建索引与执行检索（第 5～9 步）

```python
doc_embeddings = np.array([get_sentence_embedding(doc)[0] for doc in documents])
doc_embeddings = normalize_vectors(doc_embeddings)

dimension = doc_embeddings.shape[1]  # 384
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

```

* **索引类型**：`faiss.IndexFlatL2` 执行**暴力精确搜索（Exact Search）**，逐一计算查询向量与库中所有向量的 L2 距离。优点是召回率 100%、无索引训练开销；缺点是数据量极大时查询延迟会随规模线性增长。
* **检索与输出**：对 `"What is FAISS?"` 编码并归一化后调用 `index.search(query_embedding, k)`，返回 `distances`（距离矩阵）和 `indices`（文档下标矩阵）。代码中通过 `indices[0]` 映射回 `documents` 打印 Top-K 结果与距离。

---

### 四、 运行结果
<img width="755" height="205" alt="78fc4efb-0ee3-400e-bbd3-d88e2551ccc6" src="https://github.com/user-attachments/assets/a7983a7a-ee69-4391-8a44-e792aa27bbcc" />

---
### 五、 工程实践中的关键细节与改进方向

| 关注点 | 当前代码表现 | 工程优化建议 |
| --- | --- | --- |
| **批处理效率** | 循环逐条调用 `get_sentence_embedding(doc)` | 批量传入 `documents` 列表一次性编码，吞吐量更高且能真正发挥 `padding=True` 的作用 |
| **相似度指标与阈值** | 使用 `IndexFlatL2` 输出距离值 | 归一化向量若更习惯“越高越相似”的分数，可改用内积索引 `faiss.IndexFlatIP`（等价于余弦相似度） |
| **大规模向量库** | 全量精确检索 `IndexFlatL2` | 数据量增长到数十万/数百万级时，可改用 `IndexIVFFlat` 或 `HNSW` 等近似最近邻（ANN）索引平衡速度与精度 |
| **数据维度与类型** | 依赖 `float32` 数组输入 | FAISS 底层期望 `np.float32` 连续数组；若从其他 dtype 转换而来，建议显式 `.astype(np.float32)` |
