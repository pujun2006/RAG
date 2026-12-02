import os
# 1. 配置国内 Hugging Face 镜像（防止下载模型超时或报错）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Step 1: 选择支持中文的生成模型（替换 GPT-2）
# 推荐选用 Qwen2.5-0.5B-Instruct，参数量小、显存占用极低且中文能力极强
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

print("正在加载生成模型：", model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Step 2: 检查设备配置
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print("模型已成功加载至：", device)

# Step 3: 定义中文 RAG 生成函数
def generate_answer(context, query, max_new_tokens=150, temperature=0.3):
    """
    基于上下文使用对话模板生成回答
    """
    # 使用消息格式，组装严谨的系统指令与上下文
    messages = [
        {
            "role": "system",
            "content": "你是一个专业的医疗健康助手。请根据提供的背景信息简明地回答问题。",
        },
        {
            "role": "user",
            "content": f"【背景信息】\n{context}\n\n【用户问题】\n{query}",
        },
    ]

    # 套用模型专属对话模板 (Chat Template)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    # 生成回答
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,  # 控制新生成的 token 数量，防止截断
            temperature=temperature,        # 低温度降低幻觉，提高回答准确性
            top_p=0.8,
            repetition_penalty=1.1,         # 惩罚重复内容
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 仅截取并解码新生成的内容（去除 Prompt 自身）
    new_tokens = outputs[0][input_ids.shape[-1] :]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()

# Step 4: 测试生成功能
context = "糖尿病是一种慢性疾病，需要长期控制血糖。患者饮食应以低糖、高纤维为主，少食多餐。"
query = "糖尿病患者如何管理饮食？"

print("\n生成的回答：")
answer = generate_answer(context, query)
print(answer)

# Step 5: 使用 Pipeline 极简生成（可选）
print("\n[使用 Pipeline 进行优化生成]:")
pipe = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    device=0 if device == "cuda" else -1,
)

# Pipeline 传入格式化消息
messages = [
    {"role": "system", "content": "请根据背景信息简要回答。"},
    {"role": "user", "content": f"背景：{context}\n问题：{query}"},
]

pipe_output = pipe(messages, max_new_tokens=100, temperature=0.3)
# 提取模型生成的最后一轮 Message
custom_answer = pipe_output[0]["generated_text"][-1]["content"]
print(custom_answer)
