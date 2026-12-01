from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# 加载 GPT-2 模型和分词器
model_name = "gpt2"
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)

# 显式设置 pad_token，消除潜在的生成警告
tokenizer.pad_token = tokenizer.eos_token


def generate_text(prompt, max_length=100):
    """
    使用 GPT-2 模型生成文本（已添加抗重复优化）。
    """
    # 编码时同时生成 input_ids 和 attention_mask
    inputs = tokenizer(prompt, return_tensors="pt")

    # 使用模型生成文本
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,  # 显式传入 attention_mask
        max_length=max_length,
        do_sample=True,
        temperature=0.7,  # 采样温度
        top_k=50,  # Top-K 采样
        top_p=0.92,  # Nucleus (Top-P) 采样

        # ================= 解决重复的关键参数 ================= #
        repetition_penalty=1.2,  # 惩罚已生成的词（建议取值 1.1 ~ 1.5）
        no_repeat_ngram_size=3,  # 严禁出现重复的 3-gram（连续 3 个词相同）
        pad_token_id=tokenizer.eos_token_id,
        # ==================================================== #
    )

    # 解码生成的文本
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text


# 示例使用
prompt_text = "The future of artificial intelligence is"
generated_text = generate_text(prompt_text, max_length=100)
print("生成的文本:\n", generated_text)
