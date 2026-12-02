retrieval of filter conditions.py这段代码实现了一个**基于中文向量模型与 FAISS 的“语义向量检索 + 元数据过滤”原型**。整体流程是：先将中文文本编码为固定维度的归一化向量，存入 FAISS 索引；查询时先做向量相似度召回，再按 `category` 字段过滤出符合条件的文档。

---

---

## 核心模块拆解

### 1. 依赖库与中文向量模型加载

* **依赖说明**：`faiss` 负责高效向量检索，`numpy` 处理数组，`torch` 与 `transformers` 加载预训练语言模型并执行推理。
* **模型选择**：使用 `BAAI/bge-small-zh-v1.5` 提取中文语义表示。`AutoTokenizer` 负责分词与编码，`AutoModel` 输出各 token 的隐藏层向量。

### 2. 向量提取函数 `embed_texts(texts)`

这个函数把一批字符串转换成可直接用于检索的二维 `numpy` 向量矩阵（形状为 `(N, dimension)`）：

* **批量编码与对齐**：`tokenizer(texts, padding=True, truncation=True, return_tensors="pt")` 会自动将批次内文本补齐（`padding=True`）到相同长度、截断超长文本（`truncation=True`），并输出 PyTorch 张量。
* **关闭梯度计算**：`with torch.no_grad():` 禁用反向传播图构建，降低显存/内存占用并加快推理速度。
* **带 `attention_mask` 的 Mean Pooling（平均池化）**：
* `outputs.last_hidden_state` 形状为 `(batch_size, seq_len, hidden_size)`。
* `attention_mask` 标记真实 token（`1`）与填充 token（`0`）。通过 `token_embeddings * attention_mask` 将 padding 位置的向量置零，求和后再除以有效 token 数量（`torch.clamp(..., min=1e-9)` 防止除零）。


* **L2 归一化**：`torch.nn.functional.normalize(embeddings, p=2, dim=1)` 将每条向量的 L2 范数缩放到 `1`。向量归一化后，欧氏距离平方与余弦相似度之间存在单调对应关系，检索尺度更稳定。
* **转回 NumPy**：`embeddings.cpu().numpy()` 将张量移至 CPU 并转为 `float32` 类型的 NumPy 数组，供 FAISS 写入和查询。

### 3. 构建 FAISS 向量索引

* `documents` 是一个包含 `text` 与 `category` 元数据的字典列表。
* `doc_embeddings = embed_texts(doc_texts)` 生成所有文档的向量；`dimension = doc_embeddings.shape[1]` 获取向量维度（如 `bge-small-zh-v1.5` 对应 `512` 维）。
* `index = faiss.IndexFlatL2(dimension)` 创建**暴力精确检索索引**（基于 L2 欧氏距离计算）。数据量较小时精度最高、无需训练；数据量增大时通常会改用 `IndexIVFFlat` 或 `HNSW` 等近似索引。
* `index.add(doc_embeddings)` 将文档向量存入索引，FAISS 默认按 `0, 1, 2...` 的顺序为向量分配内部 ID，与 `documents` 列表下标一一对应。

### 4. 带过滤条件的检索 `search_with_filter`

FAISS 原生主要负责向量距离计算，因此这里采用**先过召回、再后过滤**的策略：

1. **编码查询词**：`query_embedding = embed_texts([query])` 生成 `(1, dimension)` 的查询向量。
2. **扩大召回数量**：`index.search(query_embedding, top_k * 2)` 返回 `distances` 和 `indices`（均为 `(1, k)` 形状）。取 `top_k * 2` 是为了防止某类别文档较少时，严格按 `top_k` 召回后过滤掉大半、导致最终结果不足 `top_k`。
3. **按元数据筛选**：遍历 `indices[0]`，通过 `documents[idx]` 读取原始文本和 `category`；若 `category is None` 或 `doc["category"] == category` 则保留，凑够 `top_k` 条即提前结束。

---

## 5. 运行结果
<img width="520" height="74" alt="b34cedf6-7924-43cd-8d5e-72613babc7e7" src="https://github.com/user-attachments/assets/1677d67c-40e5-434b-8dc7-08b2c98c360f" />

---
## 6. 实践细节与潜在改进点

| 维度 | 当前实现 | 实际落地时的注意事项 |
| --- | --- | --- |
| **BGE 模型表征方式** | 对所有 token 做 Mean Pooling | BGE 系列句向量模型通常以 `[CLS]` 向量（`outputs.last_hidden_state[:, 0]`）作为句向量表征；若使用 Mean Pooling，建议在自己的业务语料上对比检索效果。 |
| **后过滤召回率** | 固定检索 `top_k * 2` | 若目标 `category` 在库中占比很低，固定 `top_k * 2` 仍可能返回不足 `top_k` 条结果；可按需放大候选数或改用支持元数据预过滤的向量库/索引。 |
| **距离与相似度** | `IndexFlatL2` 返回 L2 距离平方 | 向量已做 L2 归一化时，距离越小越相似（范围 `[0, 4]`）；若直接用余弦相似度，也可考虑内积检索（如 `IndexFlatIP`）。 |
| **数据与索引同步** | 内存中的 `documents` 列表 + `IndexFlatL2` | 删除或修改文档时，`IndexFlatL2` 不支持原地按 ID 删除，通常需要结合 `IndexIDMap` 或重建索引并持久化保存。 |
