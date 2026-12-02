GenerativeAI.py代码在基础 GPT-2 文本生成脚本的基础上，封装了可复用的 `generate_text` 函数，并重点补充了 **显式注意力掩码（`attention_mask`）**、**填充符配置（`pad_token`）** 以及 **抑制重复生成的解码参数**，使较长序列（`max_length=100`）的输出更加稳定、自然。

---

### 一、 模型加载与 `pad_token` 配置

```python
model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# 显式设置 pad_token，消除潜在的生成警告
tokenizer.pad_token = tokenizer.eos_token

```

* **原因与作用**：原始 GPT-2 词表中只有结束符（`eos_token`），没有专门的填充符（`pad_token`）。在批量推理或传入 `attention_mask`、`pad_token_id` 时，若未指定 `pad_token`，`transformers` 可能会给出警告或报错。将其设为 `tokenizer.eos_token` 是 GPT-2 推理中的常见做法。

---

### 二、 生成函数与输入编码（`generate_text`）

```python
def generate_text(prompt, max_length=100):
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_length=max_length,
        ...
    )

```

* **`attention_mask=inputs.attention_mask`**：显式告诉模型哪些位置是真实输入 Token（值为 `1`），哪些位置是填充位（值为 `0`）。虽然单条短文本时模型通常能自动推断，但显式传入是更规范、不易出警告的写法。
* **`max_length=100`**：将总长度上限从原先的 `50` 提升到了 `100` 个 Token。序列越长，自回归生成中出现循环复读、词频过高或跑题的概率越大，因此后续加入了更强的抗重复控制。

---

### 三、 采样策略与抗重复参数解析

相比第一版只写 `top_k`、`top_p`、`temperature`，这一版明确打开了 `do_sample=True`，并增加了惩罚与去重机制：

| 参数 | 当前值 | 作用与工程意义 |
| --- | --- | --- |
| `do_sample` | `True` | **显式开启随机采样模式**。不按贪婪解码（每次只选最高概率词）走，而是按调整后的概率分布抽样，让续写更有变化。 |
| `temperature` | `0.7` | 适度压低概率分布的扁平度（小于 `1.0`），在保留多样性的同时维持语法与逻辑连贯性。 |
| `top_k` | `50` | 每一步仅保留概率排名前 `50` 的候选 Token，裁掉长尾低概率词。 |
| `top_p` | `0.92` | 从高到低累加概率，直到达到 `0.92` 为止形成候选池；与 `top_k=50` 配合使用，进一步限制生僻词跳出。 |
| `repetition_penalty` | `1.2` | **重复惩罚系数（大于 `1.0` 起惩罚作用）**。对已出现过的 Token 降低其 Logits 分数，抑制高频词或短语反复冒出；通常建议在 `1.1 ~ 1.5` 之间微调，过高会导致句式生硬或词汇怪异。 |
| `no_repeat_ngram_size` | `3` | **禁止重复 3-gram**。任何连续 3 个 Token 组成的片段在整段输出中不允许出现第二次，比上一版的 `2` 更严格，能有效阻断整短语循环。 |
| `pad_token_id` | `tokenizer.eos_token_id` | 明确指定生成阶段使用的填充符 ID，与前面的 `tokenizer.pad_token = tokenizer.eos_token` 保持一致。 |

---

### 四、 解码与调用示例

```python
generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
return generated_text

prompt_text = "The future of artificial intelligence is"
generated_text = generate_text(prompt_text, max_length=100)
print("生成的文本:\n", generated_text)

```

* 将生成的 Token ID 序列 `outputs[0]` 解码为字符串并跳过特殊符号。
* 相比直接写死脚本，封装成 `generate_text(prompt, max_length=100)` 后更容易在后续项目中复用（例如作为 Agent 里的文本生成工具或本地推理模块）。

---

### 五、 运行结果
<img width="1771" height="94" alt="ccd8650f-ea2a-4e52-9116-b3f9d2376a0e" src="https://github.com/user-attachments/assets/33c610a4-3c2f-4a32-ba07-8d1606672953" />

---
### 六、 实践微调提示

* **警惕过度惩罚**：`repetition_penalty=1.2` 叠加 `no_repeat_ngram_size=3` 对生成 100 个 Token 左右的英文续写通常很友好；但如果生成更长文本（如几百个 Token）或遇到必须重复出现的专有名词/句式时，`no_repeat_ngram_size=3` 可能会迫使模型绕路造句，此时可适当调大或改用 `repetition_penalty` 单独控制。
* **确定性复现**：由于 `do_sample=True` 会引入随机抽样，每次运行输出仍会不同；若需要固定结果，可在 `generate` 前设置 `torch.manual_seed(...)`。
