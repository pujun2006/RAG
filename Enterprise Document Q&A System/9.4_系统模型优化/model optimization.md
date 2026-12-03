model optimization.py这段代码在上一轮续写生成的基础上，针对**企业问答（RAG 问答场景）**做了进一步优化：通过**强约束 Prompt 模板**抑制模型幻觉、**调低采样随机性参数**提升回答稳定性，并将检索得到的背景上下文与用户问题拼接成结构化输入。

---

### 一、 核心流程概览

```text
加载 Qwen2.5-0.5B-Instruct 模型 → 构造“背景+问题+拒答兜底”Prompt
  → 低温度/窄采样解码生成 → 切片剔除输入 Prompt → 解码输出企业问答结果

```

---

### 二、 分步详细说明

#### 1. 模型加载与设备配置

```python
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)

```

* 与上一轮相同，加载中文指令模型 `Qwen/Qwen2.5-0.5B-Instruct`，GPU 下采用 `float16` 节省显存，CPU 下采用 `float32` 保证算子兼容与稳定。

#### 2. 约束型提示词构造（`create_prompt`）

```python
def create_prompt(context, question):
    prompt = (
        f"请严格根据以下背景信息回答问题。如果背景信息中未提及相关内容，请回答“信息不足”。\n\n"
        f"【背景信息】：\n{context}\n\n"
        f"【问题】：\n{question}\n\n"
        f"【回答】："
    )
    return prompt

```

* **防幻觉约束**：明确要求“严格根据以下背景信息回答”，减少模型利用预训练参数自由发挥或编造公司制度。
* **拒答兜底机制**：规定“未提及则回答‘信息不足’”，当检索到的 `context` 无法支撑 `question` 时，给出可控的边界响应，避免答非所问。
* **结构化分隔**：用 `【背景信息】`、`【问题】`、`【回答】` 明确划分输入与输出边界，引导模型紧跟 `【回答】：` 输出结论。

#### 3. 面向企业问答的解码与后处理（`generate_optimized_answer`）

```python
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    temperature=0.3,
    top_k=40,
    top_p=0.85,
    num_return_sequences=1,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id,
)

```

* **参数调整意图（对比上一轮）**：
* `temperature=0.3`（从 `0.7` 降至 `0.3`）：降低输出随机性，让模型更倾向选择高概率、事实贴合度高的词汇，适合制度查询、条款问答等强调准确性的场景。
* `top_k=40`、`top_p=0.85`（收紧候选集与累积概率阈值）：进一步缩小采样空间，减少跑偏或冗余发散。
* `max_new_tokens=100`：控制单次回答长度，防止啰嗦或超长生成。
* `pad_token_id=tokenizer.eos_token_id`：避免批处理或生成时因缺少 pad token 报错。


* **精确切片提取回答**：
```python
input_len = inputs["input_ids"].shape[1]
new_tokens = outputs[0][input_len:]
answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

```


跳过 `input_len` 之前的 Prompt token，仅解码模型新生成的 token 并去除首尾空白。

#### 4. 企业问答示例测试

* 传入年假政策 `context` 与提问 `question`，调用 `generate_optimized_answer` 生成回答并打印。
<img width="711" height="284" alt="033f7b5f-54ed-43a6-bccb-012be5de0074" src="https://github.com/user-attachments/assets/ec974200-5f89-4ad2-86b9-a0bf1b4d8b10" />

---

### 三、 与前几段代码的串联及改进建议

1. **端到端 RAG 串联方式**：
在实际企业知识库系统中，可将前三段代码连成完整流水线：
* 用 `BAAI/bge-small-zh-v1.5` 将企业文档与用户 `question` 转为归一化向量；
* 用 FAISS（`IndexFlatL2` 或 `IndexIVFFlat`）检索出最相关的文档片段作为 `context`；
* 传入本代码的 `generate_optimized_answer(context, question)` 生成最终答案。


2. **使用官方 Chat Template 提升指令遵循**：
`Qwen2.5-0.5B-Instruct` 经过对话模板微调，若把规则放入 `system` 消息、`【背景信息】` 与 `【问题】` 放入 `user` 消息，再通过 `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` 拼接，通常比纯文本拼接更稳健。
3. **补充推理模式与确定性选项**：
建议加上 `model.eval()` 关闭 Dropout；若希望同一问题每次输出高度一致，可将 `temperature` 进一步调低（如 `0.1`）或使用贪心解码（`do_sample=False`）。
