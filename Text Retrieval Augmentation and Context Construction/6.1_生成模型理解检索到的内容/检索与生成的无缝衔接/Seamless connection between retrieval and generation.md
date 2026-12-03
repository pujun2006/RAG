Seamless connection between retrieval and generation.py代码实现了一个**最小可运行的中文检索增强生成（RAG）原型流程**。它的核心思路是：先用中文 BERT 模型把候选文本和用户问题编码成向量，计算余弦相似度挑出最相关的 Top-N 片段，再把这些片段拼进提示词（Prompt）里，交给开源中文大模型 `Qwen/Qwen2.5-0.5B-Instruct` 生成回答。

---

### 核心架构与分步解析

#### 1. 环境与设备初始化

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

```

自动检测当前环境是否有可用的 GPU（CUDA），有则使用显卡加速推理，否则退回 CPU。

#### 2. Step 1：文本嵌入与 Mean Pooling

`generate_embeddings(texts, model_name="bert-base-chinese")` 负责把文本列表转成二维 NumPy 向量矩阵（形状为 `(文本数量, 隐藏层维度)`）：

* **分词与对齐**：`tokenizer(..., truncation=True, padding=True)` 会对批量文本做截断和填充（`[PAD]`），使同一批次内各句子的 Token 长度对齐，并生成 `attention_mask`（有效 Token 为 `1`，填充位为 `0`）。
* **推理关闭梯度**：`with torch.no_grad():` 在纯推理阶段禁用反向传播和梯度记录，降低显存/内存占用并加快速度。
* **带掩码的平均池化（Masked Mean Pooling）**：
* `outputs.last_hidden_state` 形状为 `(batch_size, seq_len, hidden_size)`。
* 乘以 `mask = inputs["attention_mask"].unsqueeze(-1)` 将 `[PAD]` 位置的向量置零，避免填充符拉偏句向量。
* `torch.clamp(mask.sum(dim=1), min=1e-9)` 计算每个句子的真实有效 Token 数，并用 `1e-9` 下限防止除零错误。
* 最后转回 CPU 并转为 `numpy` 数组，方便后续与 `scikit-learn` 衔接。



#### 3. Step 2：准备候选语料并生成向量库

`retrieved_texts` 模拟了一个小型本地知识库（4 条关于大模型、生成式 AI 与嵌入技术的中文句子），调用 `generate_embeddings` 一次性生成它们的向量表示 `retrieved_embeddings`。

#### 4. Step 3：相似度计算与 Top-N 召回

* **查询向量化**：将 `query` 包成单元素列表 `generate_embeddings([query])` 编码为查询向量。
* **余弦相似度排序**：`cosine_similarity(query_embedding, retrieved_embeddings)[0]` 计算查询向量与每条候选向量的余弦相似度，取值范围为 `[-1, 1]`（值越大表示语义越接近）。
* **选取 Top-2**：`np.argsort(similarity_scores)[-top_n:][::-1]` 将相似度从低到高排序后取最后 `top_n` 个索引，再反转成**从高到低**的顺序，最后用 `"\n".join(...)` 拼接成 `contextual_text`。

#### 5. Step 4：拼接 Prompt 并调用开源大模型生成

* **加载生成模型**：使用 `transformers.pipeline("text-generation", ...)` 加载 `Qwen/Qwen2.5-0.5B-Instruct`；有 GPU 时采用 `float16` 和 `device_map="auto"` 节省显存，CPU 下则用 `float32`。
* **构造提示词**：把 `contextual_text` 放在 `【参考信息】` 中，结合 `【问题】` 与 `【回答】` 引导模型基于给定上下文作答。
* **生成与后处理**：
* `max_new_tokens=150` 限制最多新生成 150 个 Token。
* `do_sample=False` 采用贪心解码，使输出更确定、稳定。
* `result[0]["generated_text"][len(prompt):]` 通过字符串切片裁掉开头的 Prompt 部分，只保留模型新生成的回答内容。



---

### 运行结果
<img width="1779" height="335" alt="3aa68fb2-406e-478c-9982-0ddc15d603c5" src="https://github.com/user-attachments/assets/f1a4bcf9-091a-4de6-b3e0-13558b950567" />

---
### 关键细节与潜在改进点

| 维度 | 当前实现特点 | 实际落地时的注意事项 |
| --- | --- | --- |
| **检索模型选择** | 使用 `bert-base-chinese` 做句向量检索 | 原生 BERT 未经过对比学习/句向量微调，语义检索精度通常弱于专门的中文 Embedding 模型（如 BGE 系列） |
| **模型重复加载** | `generate_embeddings` 每次调用都会重新执行 `from_pretrained` | 生产环境中应把 `tokenizer` 和 `model` 提到函数外只加载一次，避免重复读盘和占用显存 |
| **对话模板与采样参数** | 直接拼接纯文本 Prompt，且 `do_sample=False` | 指令微调模型在多轮或复杂任务中可配合 `tokenizer.apply_chat_template` 使用；若开启 `do_sample=True`，通常需设置 `temperature` 和 `top_p`（注意部分新版 Transformers 在 `do_sample=False` 时传入采样参数会给出提示） |
| **检索规模** | 内存数组 + 全量 `cosine_similarity` | 仅适合几十到几千条的小规模演示；数据量增大后应改用向量数据库或近似最近邻（ANN）索引 |
