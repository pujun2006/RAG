import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 修正 1：换用原生支持中文指令的开源大模型
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# 检查是否有可用的 GPU 并加载模型
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)

print(f"已成功加载企业问答生成模型：{model_name}，设备：{device}")


# 提示词构造（增加约束指示，降低大模型幻觉）
def create_prompt(context, question):
    prompt = (
        f"请严格根据以下背景信息回答问题。如果背景信息中未提及相关内容，请回答“信息不足”。\n\n"
        f"【背景信息】：\n{context}\n\n"
        f"【问题】：\n{question}\n\n"
        f"【回答】："
    )
    return prompt


def generate_optimized_answer(context, question):
    prompt = create_prompt(context, question)

    # 编码输入文本
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)

    # 生成回答
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,  # 修正 2：使用 max_new_tokens，仅限制新生成的字符长度
            temperature=0.3,  # 修正 3：企业问答建议降低温度（0.1~0.3），提高回答确定性与准确度
            top_k=40,
            top_p=0.85,
            num_return_sequences=1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,  # 修正 4：指定 pad_token_id 防报错
        )

    # 修正 5：精确切片解码，仅提取【新生成】的内容，切除前面的 Prompt
    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]

    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer


# ==============================================================================
# 测试企业内部问答示例
# ==============================================================================
context = "公司政策规定，所有员工在入职满一年后可以享受每年10天的带薪年假。"
question = "请问公司对于带薪年假的政策是怎样的？"

answer = generate_optimized_answer(context, question)

print("\n" + "=" * 45)
print("【生成的最终回答】:\n", answer)
print("=" * 45)
