import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 修正点 1：替换为原生支持中文的开源大模型
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# 检查是否有可用的 GPU 并将模型移动到 GPU 上
device = "cuda" if torch.cuda.is_available() else "cpu"

# 加载模型和分词器
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)

print(f"已加载生成模型：{model_name}，设备：{device}")

# 配置生成参数 (修正点 2：改用 max_new_tokens)
generation_config = {
    "max_new_tokens": 100,  # 仅限制新生成的字符长度
    "temperature": 0.7,  # 控制随机性
    "top_k": 50,  # 保留前 top_k 个候选词
    "top_p": 0.95,  # nucleus sampling 采样阈值
    "num_return_sequences": 1,
}

print("生成参数已配置完成。")


# 定义生成回答的函数
def generate_answer(context):
    # 将上下文编码为模型输入格式
    inputs = tokenizer(context, return_tensors="pt", truncation=True).to(device)

    # 使用生成模型生成回答
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=generation_config["max_new_tokens"],
            temperature=generation_config["temperature"],
            top_k=generation_config["top_k"],
            top_p=generation_config["top_p"],
            num_return_sequences=generation_config["num_return_sequences"],
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,  # 修正点 3：显式指定 pad_token_id 避免报错
        )

    # 修正点 4：切片截取【仅新生成的文本】，排除 Prompt
    input_len = inputs["input_ids"].shape[1]
    new_generated_tokens = outputs[0][input_len:]

    # 解码为文本
    answer = tokenizer.decode(
        new_generated_tokens, skip_special_tokens=True
    ).strip()
    return answer


# 测试中文上下文
test_context = (
    "机器学习可以应用于多种场景，比如图像分类和自然语言处理。它依赖于"
)

# 调用生成函数生成回答
answer = generate_answer(test_context)

print("\n" + "=" * 40)
print("【输入 Prompt】:\n", test_context)
print("\n【模型续写回答】:\n", answer)
print("=" * 40)
