embeddedGenerative_Model.py代码展示了如何将中文文本转换为稠密语义向量并计算**余弦相似度矩阵**，对比了两种常见实现路线：

1. **原生 HuggingFace Transformer（`bert-base-chinese` + 手动 Mean Pooling）**：手动分词、前向传播、用 `attention_mask` 剔除 `[PAD]` 填充位并做均值池化。适合理解底层机制或自定义池化逻辑，但原生 BERT 未针对句向量检索做句对对比微调，句向量区分度通常较弱。
2. **Sentence-Transformers（`paraphrase-multilingual-MiniLM-L12-v2`）**：工业级句向量封装，内置池化、批处理与可选 L2 归一化，语义相似度表现通常更符合直觉。

---

### 一、 Step 1：原生 BERT + 带掩码均值池化（Mean Pooling）

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

```

* **设备自动选择**：优先使用 GPU（`cuda`）加速张量计算，否则回退至 `cpu`。

```python
inputs = tokenizer(
    texts, return_tensors="pt", truncation=True, padding=True
).to(device)

```

* **批量分词与对齐**：
* `return_tensors="pt"` 返回 PyTorch 张量。
* `padding=True` 将批次内较短的句子补齐到最长句子的长度，使张量形状规整为 `(batch_size, seq_len)`。
* `truncation=True` 在超过模型最大上下文长度时自动截断。



```python
with torch.no_grad():
    outputs = model(**inputs)
    mask = inputs["attention_mask"].unsqueeze(-1)
    token_embeddings = outputs.last_hidden_state
    sum_embeddings = torch.sum(token_embeddings * mask, 1)
    sum_mask = torch.clamp(mask.sum(1), min=1e-9)
    mean_pooled = sum_embeddings / sum_mask

```

* **为什么要手写带掩码的 Mean Pooling**：
* `outputs.last_hidden_state` 形状为 `(batch_size, seq_len, hidden_size)`，每个 token 都有一个向量，其中 padding 位置属于无意义填充。
* `inputs["attention_mask"]` 原始形状为 `(batch_size, seq_len)`（有效 token 为 `1`，padding 为 `0`）；调用 `.unsqueeze(-1)` 扩展为 `(batch_size, seq_len, 1)`，以便与 `token_embeddings` 做广播乘法，把 padding 向量清零。
* `torch.clamp(mask.sum(1), min=1e-9)` 统计每条句子的有效 token 数，并设下限 `1e-9` 防止极端情况下除零。
* `torch.no_grad()` 关闭梯度计算，降低显存/内存占用并加快推理速度。



---

### 二、 Step 2 与 Step 3：文本准备与 Sentence-Transformers 对比

```python
texts = [
    "如何管理糖尿病的饮食？",
    "什么是健康的饮食习惯？",
    "糖尿病患者应避免高糖食物",
    "糖尿病与饮食的关系",
]

```

这 4 句话围绕“糖尿病”与“饮食”展开，既有共同主题，又存在语义侧重点差异（例如第 2 句偏泛化“健康饮食”，第 1、3、4 句直接关联“糖尿病 + 饮食”）。

```python
sbert_model_name = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
sbert_model = SentenceTransformer(sbert_model_name, device=device)
sbert_embeddings = sbert_model.encode(
    texts, normalize_embeddings=True
)
sbert_similarity = cosine_similarity(sbert_embeddings)

```

---

* **`SentenceTransformer.encode(..., normalize_embeddings=True)`**：
* 自动完成分词、前向推理、池化与 L2 归一化（使每个句向量的模长为 `1`）。
* 当向量已做 L2 归一化时，两个向量的点积（内积）在数学上等价于余弦相似度，因此后续存入向量库时使用内积检索（如 FAISS 的 `IndexFlatIP`）即可直接衡量余弦相似度。


* **`cosine_similarity(...)`**：
* 对形状为 `(4, d)` 的嵌入矩阵计算两两余弦相似度，输出 `(4, 4)` 对称矩阵，对角线元素为 `1.0`（自身与自身的相似度）。



---

### 三、 运行结果
<img width="718" height="330" alt="20761390-0c18-4588-81c7-51e993cf09d3" src="https://github.com/user-attachments/assets/2acff4ca-f0b8-48bc-81af-cc504241f3c8" />

---
### 四、 两种方式对比与工程建议

| 维度 | 原生 `bert-base-chinese` + Mean Pooling | `SentenceTransformer`（如多语言 MiniLM） |
| --- | --- | --- |
| **代码控制度** | 高（可自由改池化/层输出） | 封装度高，一行 `encode` 即可完成 |
| **语义检索表现** | 偏弱（原生 MLM 预训练向量空间各向异性较明显） | 更强（经过句对/释义等对比学习优化，语义区分度更好） |
| **向量归一化** | 需自行调用 `F.normalize` 或交由 `cosine_similarity` 计算 | 可通过 `normalize_embeddings=True` 直接输出单位向量 |
| **适用场景** | 教学演示、特殊层级特征提取 | 语义搜索、RAG 检索、聚类与文本匹配 |

#### 工程实践补充

1. **将句向量接入检索**：这组文本向量可直接作为数据库/索引的入库向量或查询向量；若后续接入 FAISS 等向量检索库，建议保持入库向量与查询向量使用**同一模型**和**相同的归一化策略**。
2. **模型选型与本地缓存**：首次运行会从 HuggingFace 下载模型权重（受网络环境影响可能较慢）；在中文或中英混合检索场景中，除了多语言 MiniLM，也可根据业务语料与维度需求对比测试专门针对中文或检索任务微调的 Embedding 模型。
