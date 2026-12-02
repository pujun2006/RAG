basicTextRetrieval.py代码实现了一个**基于中文嵌入模型与 FAISS 向量库的极简本地语义检索原型**（对应 RAG 检索模块中的稠密向量索引与在线检索步骤）。整体分为**模型与数据准备、带掩码池化与归一化的向量编码、FAISS 索引构建、语义检索执行**四个部分。

---

## 一、 核心模块拆解

### 1. 模型与文档准备

* **模型加载：** 使用 `transformers` 的 `AutoTokenizer` 与 `AutoModel` 加载 `BAAI/bge-small-zh-v1.5`，该模型面向中文语义表征，维度较小、推理速度快，适合本地测试。
* **文档集合：** `documents` 是内存中的 5 条中文短句列表，充当待检索的知识库片段（Chunk）。

### 2. 向量编码函数 `embed_texts(texts)`

该函数将文本列表转为二维 NumPy 浮点向量矩阵 `(N, D)`，包含三个关键处理：

* **批量分词与填充：** `tokenizer(texts, padding=True, truncation=True, return_tensors="pt")` 将变长句子对齐为张量；`with torch.no_grad():` 关闭梯度计算以降低显存/内存占用并加快推理。
* **带 `attention_mask` 的 Mean Pooling：**
* `outputs.last_hidden_state` 形状为 `(batch_size, seq_len, hidden_size)`。
* 乘以扩展后的 `attention_mask`可将 `[PAD]` 填充位置的向量置零，避免无效词元拉低句向量均值。
* 除以有效词元数量（`torch.clamp(..., min=1e-9)` 防止除零），得到句级平均池化向量。


* **L2 归一化与转 NumPy：** `F.normalize(..., p=2, dim=1)` 将每个句向量映射到单位超球面（模长为 1），随后通过 `.cpu().numpy()` 转为 FAISS 接受的连续 `float32` NumPy 数组。

### 3. FAISS 索引构建

* **获取维度：** `dimension = doc_embeddings.shape[1]` 读取嵌入向量的特征维度。
* **创建暴力 L2 索引：** `faiss.IndexFlatL2(dimension)` 采用精确欧氏距离计算，不压缩向量，适合中小规模数据集做精确基线检索。
* **写入向量：** `index.add(doc_embeddings)` 将文档向量存入索引，内部下标 `0..N-1` 与 `documents` 列表索引一一对应。

### 4. 检索函数 `search(query, top_k=2)` 与测试

* **查询编码与检索：** 先对 `query` 调用 `embed_texts([query])` 生成 `(1, D)` 向量，再调用 `index.search(query_embedding, top_k)` 返回最相似的 `top_k` 个结果：
* `distances`：形状 `(1, top_k)` 的 L2 距离平方值，**越小表示越相似**。
* `indices`：形状 `(1, top_k)` 的文档下标数组。


* **结果映射与输出：** 将下标映射回 `documents` 文本与对应距离并打印。以 `"计算机如何理解文本？"` 查询时，最匹配的是 `"自然语言处理使得计算机能够理解和生成文本。"`。

---

## 二、 关键细节与工程注意点

* **L2 距离与余弦相似度的关系：** 向量经过 L2 归一化后，欧氏距离平方 $d^2$ 与余弦相似度 $\cos\theta$ 满足 $d^2 = 2 - 2\cos\theta$。因此 `IndexFlatL2` 排序等价于余弦相似度排序，距离越小语义越近。
* **BGE 模型的特殊性：** BGE 系列模型通常在检索任务中更常取 `[CLS]` 位置向量（`token_embeddings[:, 0]`）并做归一化，或按官方建议为查询拼接检索指令前缀；当前代码采用 `attention_mask` 加权 Mean Pooling 同样能跑通，但在更高精度要求下可对比 `[CLS]` 与官方推荐用法。
* **推理设备与评估模式：** 代码未显式调用 `model.eval()`（会保留 Dropout 等训练态行为）也未迁往 GPU（`.to("cuda")`），数据量小时影响不大，文本量增大时建议加上 `model.eval()` 与设备判断。
* **扩展方向：** 当前属于单路稠密向量检索；若接入真实业务文档，通常还需补充文档解析、合理分块、BM25 混合检索、重排序（Reranker）以及与生成模块的上下文拼装逻辑。
---
## 三、 运行结果
<img width="580" height="110" alt="86d10d0e-513c-4974-91d5-a683249ab866" src="https://github.com/user-attachments/assets/6678d3c7-5946-4022-9343-b075d0990c1c" />
