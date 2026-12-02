import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 使用适合中文对话/指令跟随的模型（以 Qwen2.5 为例）
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


def generate_answer(context, query):
    # 1. 按照标准的对话 Message 格式组织输入
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的文档问答助手。请严格根据用户提供的上下文信息简明扼要地回答问题，不要添加多余的废话和自我重复。",
        },
        {
            "role": "user",
            "content": f"上下文信息：\n{context}\n\n问题：{query}",
        },
    ]

    # 2. 使用 tokenizer 自动套用该模型专属的对话模板
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    # 3. 转化为张量
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]

    # 4. 生成回答
    with torch.no_grad():
        output_sequences = model.generate(
            input_ids,
            max_new_tokens=100,
            temperature=0.3,  # 适当降低温度，让回答更稳定、事实性更强
            top_p=0.8,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 5. 截取并仅解码新生成的部分
    new_tokens = output_sequences[0][input_ids.shape[-1] :]
    generated_answer = tokenizer.decode(new_tokens, skip_special_tokens=True)

    return generated_answer.strip()


# 测试数据
context_info = "人工智能是一种模仿人类智能的技术，广泛应用于自动驾驶、医疗诊断、自然语言处理和金融风控等领域。"
query_text = "人工智能的应用有哪些？"

# 执行生成
answer = generate_answer(context_info, query_text)
print("生成的回答:")
print(answer)

# 多条上下文信息（假设来自检索模块）
contexts = [
    "人工智能在医疗领域的应用可以帮助医生进行疾病诊断和个性化治疗。",
    "在金融领域，人工智能用于预测市场趋势和辅助投资决策。",
    "在教育领域，人工智能帮助实现个性化学习和自动化评分。"]
query_text = "人工智能的应用有哪些？"


# 将多个上下文信息合并为一个输入
def merge_contexts(contexts):
    return " ".join(contexts)


# 生成摘要的函数
def generate_summary(contexts, query):
    context = merge_contexts(contexts)
    input_text = f"上下文信息: {context}\n问题: {query}\n摘要:"
    inputs = tokenizer(input_text, return_tensors="pt")

    output_sequences = model.generate(
        inputs["input_ids"],
        max_length=150,
        temperature=0.4,
        top_k=50,
        top_p=0.85,
        num_return_sequences=1)

    # 解码生成的序列
    generated_summary = tokenizer.decode(output_sequences[0],
                                         skip_special_tokens=True)
    return generated_summary


# 生成摘要
summary = generate_summary(contexts, query_text)
print("生成的摘要:")
print(summary)
