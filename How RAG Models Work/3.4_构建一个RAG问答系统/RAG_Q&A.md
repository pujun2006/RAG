RAG_Q&A.py代码实现了一个**本地化中文 RAG（检索增强生成）问答原型**。它先从小型中文知识库中检索与问题最相关的片段，再把这些片段拼入提示词交给大语言模型生成回答，从而降低纯靠模型参数记忆带来的“幻觉”与知识过时问题。

---

### 核心架构与模块拆解

#### 1. 镜像配置与依赖加载

* `os.environ["HF_ENDPOINT"] = "[https://hf-mirror.com](https://hf-mirror.com)"` 必须在导入 `sentence_transformers` 或 `transformers` 之前设置，这样底层下载模型权重和配置文件时会走镜像源，减少超时或网络异常。
* 引入了 `faiss` 做向量索引、`torch` 与 `transformers` 加载生成模型、`sentence_transformers` 计算文本向量。

#### 2. 模型初始化（检索 + 生成）

* **检索模型（Embedding）**：使用 `BAAI/bge-small-zh-v1.5`，负责把中文句子映射为稠密向量，用于语义相似度匹配。
* **生成模型（LLM）**：使用 `Qwen/Qwen2.5-0.5B-Instruct`，属于轻量级指令微调模型，适合在单机或低显存环境下快速跑通本地推理流程。

#### 3. 知识库向量化与 FAISS 索引构建

* `documents` 存放了 5 条中文领域说明文本（当前属于内存级小数据集，生产环境通常会先做文本切分 Chunking 并持久化到向量库）。
* `normalize_embeddings=True` 对输出向量做 **L2 归一化**（即把向量缩放到单位长度）。在单位向量下，欧氏距离（L2）的平方与余弦相似度存在单调对应关系，语义距离衡量更稳定。
* `faiss.IndexFlatL2(dimension)` 创建精确暴力的 L2 距离索引，并调用 `index.add(...)` 将文档向量写入索引。

#### 4. 检索模块 `retrieve_context(query_text, top_k=2)`

1. 将用户查询同样编码并做 L2 归一化，注意传入的是列表 `[query_text]`，因为编码器通常按批次处理。
2. `index.search(query_embedding, top_k)` 返回距离矩阵 `distances` 和下标矩阵 `indices`（形状均为 `(1, top_k)`）。
3. 通过 `indices[0]` 取出最相关的 `top_k` 条原始文档作为上下文。

#### 5. 生成模块 `generate_answer(contexts, query)`

* **上下文与 Chat Template 组装**：将检索到的文档格式化为列表，放入 `system` 与 `user` 消息中。`system` 提示词明确要求“严格根据提供的背景信息”且“不要添加多余废话”，约束模型忠于上下文。
* `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` 会按 Qwen2.5 规定的特殊标记拼接对话历史，并在末尾加上引导助手开始回复的提示符。
* **推理与解码裁剪**：
* 在 `torch.no_grad()` 下调用 `model.generate(...)` 关闭梯度计算以节省显存/内存并加速推理。
* `temperature=0.3`、`top_p=0.8`、`do_sample=True` 倾向于选择高概率词，兼顾一定流畅度与事实稳定性。
* `output_sequences[0][input_ids.shape[-1]:]` 是关键细节：`generate` 默认返回“输入 tokens + 新生成 tokens”的完整序列，切片截取 `input_ids.shape[-1]` 之后的部分，才能只解码出模型的新回复，避免把提示词一起打印出来。



#### 6. 协同流程 `RAG_system(query)`

串联“检索上下文 -> 打印中间结果 -> 调用生成模块 -> 返回答案”的端到端链路，并以 `"人工智能的应用有哪些？"` 完成一次本地验证。

---

### 运行结果
<img width="796" height="370" alt="c1fb1598-0175-4d96-a7cb-ac16fb585ae8" src="https://github.com/user-attachments/assets/76aa5cc4-7988-4e9c-aa4d-7930e72bb8af" />

---
### 关键细节与潜在改进点

| 维度 | 当前实现 | 实际落地时的注意事项 |
| --- | --- | --- |
| **相似度度量** | `IndexFlatL2` + L2 归一化 | 若改用内积检索（`IndexFlatIP`），归一化后的内积直接等价于余弦相似度，语义检索中更常见。 |
| **文本长度与切分** | 5 条短句直接整句入库 | 长文档需先按字符/语义分块（Chunk），否则单条向量语义会被稀释，且容易超出上下文窗口。 |
| **模型规模与设备** | `0.5B` 模型默认 CPU/自动设备 | 0.5B 参数量小、推理快，但复杂推理或严格遵循约束的能力有限；若换更大模型，建议显式指定设备（如 `device_map="auto"` 或 `.to("cuda")`）。 |
| **检索兜底机制** | 无阈值过滤，固定返回 `top_k=2` | 当知识库中没有相关内容时，强行塞入不相关上下文仍可能引发误答，实际系统常结合相似度阈值或拒答策略。 |
