generative model.py这段代码承接前两步的**向量化**与**向量检索**，实现了 RAG（检索增强生成）或文本生成流水线中的**生成阶段（Generator）**：加载中文因果语言模型（Causal LM），根据给定的上下文/Prompt 采样生成后续文本，并只提取新生成的部分返回。

---

### 一、 核心流程概览

```text
选择计算设备 (GPU/CPU) → 加载 Qwen2.5-0.5B-Instruct 分词器与模型 → 配置采样参数
  → Prompt 分词编码 → model.generate() 自回归采样 → 切片剔除输入 Prompt → 解码输出新文本

```

---

### 二、 分步详细说明

#### 1. 加载模型、精度设置与设备分配

```python
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)

```

* **模型选型**：使用 `AutoModelForCausalLM` 加载 `Qwen/Qwen2.5-0.5B-Instruct`（0.5B 参数量的中文指令微调因果语言模型，适合本地快速测试与轻量部署）。
* **数据类型与显存**：在 GPU（`cuda`）上使用 `torch.float16` 半精度以减少显存占用并加快推理；在 CPU 上使用 `torch.float32` 以保证数值兼容性与稳定性（部分 CPU 对 `float16` 算子支持有限或较慢）。

#### 2. 配置文本生成（解码）参数

```python
generation_config = {
    "max_new_tokens": 100,
    "temperature": 0.7,
    "top_k": 50,
    "top_p": 0.95,
    "num_return_sequences": 1,
}

```

* **`max_new_tokens`**：限定**最多新生成的 token 数量**（而非包含输入 Prompt 在内的总长度），避免输入过长时输出被意外截断或完全不生成。
* **`do_sample=True`**：开启随机采样（区别于贪心搜索 `do_sample=False`），配合以下参数控制多样性和确定性：
* **`temperature`（`0.7`）**：缩放 logits 分布。值越低越保守/确定，越高越发散/有创意。
* **`top_k`（`50`）**：每一步只从概率最高的 50 个候选 token 中采样，过滤掉低概率长尾词。
* **`top_p`（`0.95`）**：核采样（Nucleus Sampling），从累计概率达到 `0.95` 的最小候选词集合中采样，动态适应不同上下文的分布集中度。
* **`num_return_sequences`（`1`）**：每个输入返回 1 条生成序列。



#### 3. 推理生成与仅提取新增内容（`generate_answer`）

```python
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        ...
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
    )

input_len = inputs["input_ids"].shape[1]
new_generated_tokens = outputs[0][input_len:]
answer = tokenizer.decode(new_generated_tokens, skip_special_tokens=True).strip()

```

* **`with torch.no_grad():`**：推理阶段关闭梯度计算，节省显存/内存。
* **`pad_token_id=tokenizer.eos_token_id`**：许多 CausalLM 默认没有独立的 padding token 或未设置 `pad_token_id`，显式绑定为 `eos_token_id` 可避免 `generate()` 发出告警或报错。
* **切片截取新 Token**：`model.generate()` 返回的 `outputs[0]` 是**输入 token + 新生成 token** 的拼接序列。通过 `input_len = inputs["input_ids"].shape[1]` 拿到输入长度，切片 `outputs[0][input_len:]` 即可只保留模型新续写/回答的内容，再用 `decode(..., skip_special_tokens=True)` 还原为干净字符串。

#### 4. 测试运行

* 传入半句中文上下文 `"机器学习可以应用于多种场景，比如图像分类和自然语言处理。它依赖于"`，调用 `generate_answer` 完成续写并打印结果。

---

### 三、 实用改进与衔接建议

1. **Instruct 模型建议使用对话模板（Chat Template）**：
当前代码把 `test_context` 当作纯续写文本直接传入 `tokenizer(...)`。`Qwen2.5-0.5B-Instruct` 是指令微调模型，若用于问答或 RAG（将检索到的文档拼入上下文让模型回答），更推荐使用 `tokenizer.apply_chat_template(...)` 构造 system / user 消息，指令遵循效果会更稳定。
2. **与前两步（FAISS 检索）串联为完整 RAG**：
实际使用时，可先用第一步的向量模型编码用户问题，再用第二步的 FAISS 索引检索出 Top-K 相关文档片段，拼接进 Prompt 后传给本段代码的 `generate_answer()`，即可形成完整的“检索 → 增强上下文 → 生成回答”链路。
3. **推理模式与重复惩罚**：
生产或长时间运行脚本时，可加上 `model.eval()`；若发现续写出现局部词语循环，可酌情加入 `repetition_penalty`（如 `1.05～1.15`）进行微调。

---
### 四、 运行结果
<img width="1544" height="339" alt="3deafff2-6ba5-46b6-b576-310639a67595" src="https://github.com/user-attachments/assets/d32bd1f7-9f45-471c-bb1a-a6e810748cbf" />
