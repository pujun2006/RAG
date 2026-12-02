RAG_BasicProcess.py代码实现了一个基于**中文 GPT-2 生成模型**与 **FAISS 语义向量检索**的本地 RAG（检索增强生成）问答原型。相比前一段代码，它把生成底座换成了中文 GPT-2（`uer/gpt2-chinese-cluecorpussmall`），向量模型换成了 `shibing624/text2vec-base-chinese`，并在解码阶段加入了防重复、防死循环的参数控制。

下面按核心改动与执行流程拆解说明：

---

### 一、 模型与索引配置（第 1～3 步）

* **中文生成模型（`uer/gpt2-chinese-cluecorpussmall`）**：基于 CLUECorpusSmall 中文语料训练的 GPT-2 语言模型。由于它是**基础续写语言模型**而非经过深度指令对齐的对话模型，对提示词格式更敏感，容易出现“接着往下编”或复读机现象，因此后续解码参数调得比较克制。
* **显式配置 `pad_token**`：检查 `tokenizer.pad_token` 是否为空，若为空则设为 `tokenizer.eos_token`，保证批处理或传入 `attention_mask` 时不会因缺少填充标记报错。
* **中文语义向量与 FAISS 索引**：
* 使用 `shibing624/text2vec-base-chinese` 将 `documents` 编码为归一化向量（`normalize_embeddings=True`）。
* 构建 `faiss.IndexFlatIP(dimension)`，利用归一化向量的内积等价于余弦相似度来做精确检索。



---

### 二、 检索与提示词组装（`retrieve_document` 与 `generate_response` 前半段）

* **单条召回（`top_k=1`）**：`retrieve_document` 只取相似度最高的 1 条文档作为 `context`。好处是上下文精简、噪声少；缺点是当答案跨多句或信息分散时容易漏掉补充线索。
* **续写式 Prompt 拼接**：
```python
prompt = f"背景知识：{context} 问题：{query} 回答："

```


采用“背景知识—问题—回答”的纯文本拼接格式，引导基础 GPT-2 在“回答：”之后顺着语义继续生成。

---

### 三、 推理与防复读解码控制（`model.generate`）

小型 GPT-2 类模型在采样生成时最常见问题是**循环复读**或**无休止续写**，这里通过多重约束做了针对性处理：

* **`max_new_tokens=100`**：只限制“新生成的 Token 上限”为 100，避免像老式 `max_length` 那样把较长的 `context + query` 一起算进去导致输出被截断。
* **采样与截断组合**：`do_sample=True` 配合 `temperature=0.7`、`top_k=50`、`top_p=0.9`，在保证一定表达自然度的同时裁掉低概率词。
* **抗重复机制**：
* `repetition_penalty=1.2`：对已出现过的 Token 施加惩罚，降低其再次被选中的概率，缓解死循环。
* `no_repeat_ngram_size=2`：禁止连续出现相同的 2-gram 短语，减少局部短语反复出现。


* **输出裁切与重复检索提示**：
* 通过 `outputs[0][input_length:]` 剥离输入 Prompt，仅解码模型新生成的 Token。
* 注意主流程末尾调用了两次 `retrieve_document(query_text)`（一次在 `generate_response` 内部，一次在 `print` 语句中）；实际工程中通常只检索一次并复用结果，避免重复计算向量和检索。



---

### 四、 运行结果
<img width="1760" height="110" alt="5b74dac5-1b11-4f5f-88fb-66d83f9ebd57" src="https://github.com/user-attachments/assets/f9df694d-b35c-4f03-8a8a-75581f8572da" />

---
### 五、 潜在风险与改进建议

1. **基础 GPT-2 缺乏强指令遵循能力**：遇到“什么是机器学习？”时，模型可能直接复述背景知识，也可能顺着文本习惯写出不完整或偏散的续写；若需要更稳定的问答表现，可改用现代中文指令微调模型，或配合 `tokenizer.apply_chat_template`。
2. **显式传入 `attention_mask**`：`tokenizer(prompt, return_tensors="pt")` 返回的 `inputs` 字典中已包含 `input_ids` 和 `attention_mask`，传参时可直接解包 `**inputs`（同时注意 `inputs` 所在设备需与 `model.device` 一致，例如 GPU 推理时需 `.to(model.device)`）。
3. **检索结果复用与 `top_k` 调整**：将 `retrieved_docs` 一次性取出后同时用于构造 Prompt 和打印参考文档，可减少冗余编码与检索开销；真实文档场景下可按需调大 `top_k` 并引入重排序。
