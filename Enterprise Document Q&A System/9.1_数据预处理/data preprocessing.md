data preprocessing.py代码实现了一个完整的**文本向量化与本地持久化流水线**（常见于检索增强生成 RAG、语义搜索或文本聚类任务）。它将中文文本转化为归一化的稠密向量（Dense Embeddings），并保存为 `.npy` 文件供后续检索或计算相似度使用。

---

### 一、 核心流程概览

```text
原始文本 → 数据清洗 → 分词 (Tokenizer) → Transformer 编码 → Mean Pooling + L2 归一化 → NumPy 矩阵持久化 (.npy)

```

---

### 二、 分步详细说明

#### 0. 环境与设备检测

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

```

* 自动检测当前机器是否有可用的 NVIDIA GPU（CUDA），有则使用 `cuda` 加速推理，否则回退到 `cpu`。

#### 1. 创建示例数据集与数据清洗（Step 1）

```python
df["text"] = (
    df["text"].str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
)

```

* 用 `pandas.DataFrame` 构造了包含 `doc_id` 和中文 `text` 的示例数据。
* **清洗操作**：将连续空白字符压缩为单个空格、去掉首尾空格、并将英文字母统一转为小写（注意示例第 2 条文本中存在笔误“自然自然语言处理”，实际业务中建议在清洗或预处理阶段一并处理）。

#### 2. 加载模型与池化/向量化函数（Step 2）

* **加载模型与分词器**：选用 `BAAI/bge-small-zh-v1.5`（中文轻量级语义嵌入模型），并将模型切到 `model.eval()` 推理模式以关闭 Dropout 等训练层。
* **`mean_pooling` 函数**：
* Transformer 输出的 `model_output[0]` 包含每个 token 的向量，形状通常为 `(batch_size, seq_len, hidden_size)`。
* 通过 `attention_mask` 扩展维度并相乘，把 padding 位置的向量置零；再用分子求和除以有效 token 数量（`torch.clamp(..., min=1e-9)` 防止除零），得到句向量。


* **`generate_embedding` 函数**：
* `tokenizer(...)` 将单条文本转为 PyTorch 张量，开启截断（`truncation=True`）和最大长度限制（`max_length=512`）。
* `with torch.no_grad():` 禁用梯度计算，降低显存/内存占用并加快推理。
* `torch.nn.functional.normalize(..., p=2, dim=1)` 进行 **L2 归一化**，使每个向量的模长为 `1`。归一化后，**两个向量的点积（Dot Product）就等价于余弦相似度（Cosine Similarity）**，检索时计算更快。
* 最后转回 CPU、去掉多余维度（`squeeze()`）并转为 NumPy 数组。



#### 3. 批量生成向量与持久化存储（Step 3）

```python
embeddings = np.vstack(df["embedding"].values).astype("float32")
doc_ids = df["doc_id"].values

np.save("embeddings.npy", embeddings)
np.save("doc_ids.npy", doc_ids)

```

* `np.vstack(...)` 将每条文档的 1D 向量垂直堆叠成一个 **2D 矩阵**，形状为 `(文档数量, 向量维度)`（`bge-small-zh-v1.5` 输出维度为 `512`）。
* 显式转换为 `float32`，兼顾精度与存储/计算效率。
* 分别保存 `embeddings.npy` 与 `doc_ids.npy`，保证向量矩阵的行索引与文档 ID 一一对应。

---

### 三、 运行结果
<img width="695" height="455" alt="6682a89d-ed79-499f-9e43-fb372b171dbe" src="https://github.com/user-attachments/assets/ce774f56-72f9-48a5-8786-fa7b43de3790" />

---
### 四、 实用改进建议

1. **批量推理（Batching）替代逐条 `.apply()**`：
当前代码对每条文本单独调用一次 `generate_embedding`，文档量增大时会较慢。可将 `df["text"].tolist()` 直接传入 `tokenizer(..., padding=True)` 一次性批量编码，吞吐量会明显提升。
2. **模型池化策略核对**：
`bge` 系列模型在官方检索场景中常使用 `[CLS]` token 向量或 Mean Pooling，具体取决于下游任务表现；若用于中文检索，也可在查询句（query）侧对比是否需要加指令前缀（`bge-zh-v1.5` 检索时通常直接编码或按官方建议微调/测试）。
3. **后续检索示例**：
读取保存的文件后，可用矩阵乘法快速计算查询向量与所有文档的相似度：
```python
saved_emb = np.load("embeddings.npy")  # shape: (N, D)
saved_ids = np.load("doc_ids.npy")     # shape: (N,)
query_emb = generate_embedding("什么是计算机视觉")
scores = saved_emb @ query_emb         # 已归一化，点积即余弦相似度
top_idx = np.argsort(-scores)[:2]

```
