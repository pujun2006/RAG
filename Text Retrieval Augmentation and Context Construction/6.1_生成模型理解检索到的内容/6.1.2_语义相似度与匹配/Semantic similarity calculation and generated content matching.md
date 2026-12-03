Semantic similarity calculation and generated content matching.py代码实现了一个**最小可运行的中文 RAG（检索增强生成，Retrieval-Augmented Generation）原型**。整体流程分为两部分：**向量检索**（用中文 BERT 把文本转为向量并计算余弦相似度，挑出最相关的句子）和**上下文增强生成**（把检索到的句子拼进 Prompt，交给 Qwen2.5-0.5B-Instruct 生成答案）。

---

### 核心模块逐段解析

#### 1. 环境与设备设置

* `device = "cuda" if torch.cuda.is_available() else "cpu"`：自动检测是否有可用的 NVIDIA GPU，有则使用 `cuda` 加速计算，否则回退到 `cpu`。

#### 2. Step 1：带 Attention Mask 的 Mean Pooling 嵌入函数

`generate_embeddings(texts, model_name="bert-base-chinese")` 负责把一批中文文本编码为固定维度的向量（`bert-base-chinese` 输出维度为 768）：

* **批量分词与对齐**：`tokenizer(texts, return_tensors="pt", truncation=True, padding=True)` 会把同一批句子截断到最大长度并对短句补零（Padding），同时生成 `attention_mask`（有效 Token 为 `1`，补零位置为 `0`）。
* **推理关闭梯度**：`with torch.no_grad():` 在纯推理阶段禁用反向传播和梯度记录，降低显存/内存占用并加快运行速度。
* **剔除 Padding 的均值池化（Mean Pooling）**：
* `mask = inputs["attention_mask"].unsqueeze(-1)` 将掩码形状从 `[batch_size, seq_len]` 扩充为 `[batch_size, seq_len, 1]`，以便与 `[batch_size, seq_len, hidden_size]` 的 `last_hidden_state` 广播相乘。
* `torch.sum(outputs.last_hidden_state * mask, dim=1)` 只累加真实 Token 的向量，避免补零位置污染句向量。
* `sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)` 统计每句话的有效 Token 数量，并用 `1e-9` 下限防止除零错误。
* 最后 `sum_embeddings / sum_mask` 得到句向量，并转回 NumPy 数组。



#### 3. Step 2 ~ 5：向量化、相似度计算与 Top-N 筛选

* **向量生成**：分别对候选语料 `retrieved_texts` 和用户提问 `query` 调用 `generate_embeddings`，得到形状分别为 `(4, 768)` 和 `(768,)` 的向量。
* **余弦相似度排序**：
* `cosine_similarity([query_embedding], retrieved_embeddings)[0]` 计算查询向量与每条候选向量的余弦相似度，取值范围通常在 `[-1, 1]`（越高表示语义越接近）。
* `np.argsort(similarity_scores)[-top_n:][::-1]` 先按升序取得分最高的 `top_n`（此处为 `2`）个索引，再通过 `[::-1]` 反转为**从高到低**排序。


* **拼接上下文**：`contextual_text = "\n".join(...)` 将得分最高的两条文本按换行拼接，作为后续生成阶段的参考依据。

#### 4. Step 6：Prompt 组装与大模型生成

* **加载生成模型**：使用 `pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct", ...)` 加载轻量级指令模型；有 GPU 时使用 `torch.float16` 和 `device_map="auto"` 节省显存。
* **构造 RAG Prompt**：将 `contextual_text` 和 `query` 填入固定模板，引导模型优先依据参考信息作答。
* **确定性生成与截取**：
* `max_new_tokens=150` 限制新生成的最大 Token 数；`do_sample=False` 采用贪心解码，使多次运行结果更稳定可复现。
* `result[0]["generated_text"][len(prompt):]` 切片去掉原始 `prompt` 前缀，只保留模型新生成的回答内容。



---

### 运行结果
<img width="1790" height="384" alt="0c439c69-4ec7-472a-b306-db5f10d52d78" src="https://github.com/user-attachments/assets/02944018-4c00-46c8-91ca-7bd2cea464cd" />

---
### 实践中的关键细节与潜在坑点

| 环节 | 现状说明 | 改进建议 |
| --- | --- | --- |
| **嵌入模型选型** | `bert-base-chinese` 未经过句子级对比学习微调，直接做 Mean Pooling 的语义检索精度有限。 | 检索场景建议替换为专用中文 Embedding 模型（如 `BAAI/bge-small-zh-v1.5` 或 `BAAI/bge-base-zh-v1.5`），并在计算相似度前对向量做 L2 归一化。 |
| **重复加载模型** | 当前 `generate_embeddings` 每次调用都会重新 `from_pretrained` 加载分词器和权重，效率低。 | 建议在函数外部初始化一次 `tokenizer` 和 `model`，或将其封装进类/缓存对象中复用。 |
| **对话模板与长度控制** | 直接拼接纯文本 Prompt 在部分 Instruct 模型上不如使用 `tokenizer.apply_chat_template` 规范；且 `device_map="auto"` 传入 `None` 时需注意 `transformers` 版本兼容性。 | 对 Instruct 模型可使用对话模板格式化消息；同时注意语料变长时控制 `contextual_text` 总长度，避免超出模型上下文窗口。 |
