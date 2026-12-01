gpt2.py代码使用 Hugging Face 的 `transformers` 库和 `PyTorch`，加载预训练的 **GPT-2** 模型，根据给定的英文提示语（Prompt）进行**自回归文本续写（Text Generation）**。

---

### 一、 导入依赖与加载模型

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

```

* `GPT2LMHeadModel`：带有语言建模头（Language Modeling Head）的 GPT-2 模型，专门用于预测下一个词（Token）的概率分布，适合文本生成任务。
* `GPT2Tokenizer`：GPT-2 专用的分词器（基于 Byte-Level BPE），负责将字符串拆分为子词并映射为词表 ID，也能把 ID 还原为文本。
* `torch`：PyTorch 深度学习框架，提供张量（Tensor）计算与模型推理支持。

```python
model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

```

* 指定使用基础版 `"gpt2"`（约 1.24 亿参数）。首次运行会自动从 Hugging Face Hub 下载权重与词表文件并缓存在本地。
* 默认情况下模型在 CPU 上运行；若有 GPU，通常还会配合 `model.to("cuda")` 加速推理。

---

### 二、 输入编码

```python
prompt = "Artificial intelligence can help in"
inputs = tokenizer(prompt, return_tensors="pt")

```

* 将提示语编码为模型可接受的输入字典（包含 `input_ids` 和 `attention_mask`）。
* `return_tensors="pt"` 表示返回 **PyTorch 张量（`torch.Tensor`）**，形状通常为 `[batch_size, sequence_length]`。

---

### 三、 文本生成与解码参数（`model.generate`）

`model.generate()` 会循环预测下一个 Token 并拼接到序列末尾，直到达到长度上限或遇到结束符。关键参数作用如下：

| 参数 | 当前值 | 作用说明 |
| --- | --- | --- |
| `input_ids` | `inputs["input_ids"]` | 输入文本对应的 Token ID 张量。 |
| `max_length` | `50` | 生成结果（包含输入提示语）的最大 Token 总数。若想只控制“新生成”的长度，通常改用 `max_new_tokens`。 |
| `num_return_sequences` | `1` | 最终返回的生成序列条数。 |
| `no_repeat_ngram_size` | `2` | 禁止任意连续 **2 个 Token**（2-gram）在生成中重复出现，减少“车轱辘话”或循环复读。 |
| `top_k` | `50` | 每一步只从概率最高的 **50 个**候选词中采样，过滤掉极低概率的噪声词。 |
| `top_p` | `0.95` | **核采样（Nucleus Sampling）**：按概率从高到低累加，取累计概率达到 **0.95** 的最小候选词集合进行采样，使候选池随上下文动态变化。 |
| `temperature` | `0.7` | **温度系数**：在采样前缩放 Logits。小于 `1.0`（如 `0.7`）会使概率分布更集中、输出更稳健连贯；大于 `1.0` 则更发散、随机。 |

---

### 四、 解码与输出结果

```python
generated_text = tokenizer.decode(output_sequences[0], skip_special_tokens=True)
print("输入提示语:", prompt)
print("生成的文本:", generated_text)

```

* `output_sequences[0]` 取出第一条生成序列的 Token ID 列表。
* `tokenizer.decode(..., skip_special_tokens=True)` 将 Token ID 转回可读字符串，并跳过特殊符号（如 BOS/EOS 等）。
<img width="1434" height="135" alt="9f02468e-761d-44e4-8c04-f0e7f8a94d01" src="https://github.com/user-attachments/assets/f1fdec06-1679-43da-817b-b8c512fb9877" />

---

### 五、 常见使用细节与改进点

1. **随机性控制**：因为启用了采样（`top_k` / `top_p` / `temperature`），每次运行结果可能不同；若需复现结果，可在运行前调用 `torch.manual_seed(42)`。
2. **GPT-2 语言能力边界**：基础版 `gpt2` 主要在英文语料上训练，对中文理解与生成能力较弱，且无现代对话对齐（RLHF/SFT），更适合做**文本续写演示**而非复杂问答助手。
3. **批量生成与 `pad_token**`：当 `batch_size > 1` 或输入长度不一致时，GPT-2 默认没有设置 `pad_token_id`，常需显式将 `tokenizer.pad_token_id = tokenizer.eos_token_id` 传入 `generate()` 以避免警告或报错。
