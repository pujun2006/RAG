import faiss
import numpy as np
import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
)

# ==========================================
# 1. 初始化中文检索与生成模型
# ==========================================
print("正在加载模型...")

# 检索模型（中文专属高性能 Embedding 模型）
retrieval_model_name = "BAAI/bge-small-zh-v1.5"
tokenizer_retrieval = AutoTokenizer.from_pretrained(retrieval_model_name)
model_retrieval = AutoModel.from_pretrained(retrieval_model_name)

# 生成模型（中文对话/指令跟随大模型）
generation_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer_generation = AutoTokenizer.from_pretrained(generation_model_name)
model_generation = AutoModelForCausalLM.from_pretrained(generation_model_name)

# ==========================================
# 2. 准备文档库与 FAISS 索引构建
# ==========================================
documents = [
    "人工智能是一种模仿人类智能的技术，用于处理复杂的任务。",
    "深度学习基于神经网络，是机器学习的一个分支。",
    "自然语言处理帮助计算机理解和生成人类语言。",
    "机器学习使得计算机能够从数据中自动学习模式。",
    "数据科学帮助分析并提取复杂数据中的有用信息。",
]


# 高精度的带掩码与 L2 归一化的向量化函数
def embed_texts(texts):
    inputs = tokenizer_retrieval(
        texts, padding=True, truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model_retrieval(**inputs)

    # 结合 attention_mask 进行精准 Pooling
    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"].unsqueeze(-1)
    sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
    sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
    embeddings = sum_embeddings / sum_mask

    # L2 归一化
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    return embeddings.cpu().numpy()


# 构建 FAISS 索引
doc_embeddings = embed_texts(documents)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)


# ==========================================
# 3. 核心 RAG 函数组装
# ==========================================
# 检索模块
def retrieve_context(query, top_k=2):
    query_embedding = embed_texts([query])
    distances, indices = index.search(query_embedding, top_k)
    return [documents[i] for i in indices[0]]


# 生成模块
def generate_answer(contexts, query):
    context_text = "\n".join(
        [f"- {ctx}" for ctx in contexts]
    )  # 列表化格式利于大模型阅读

    # 构造标准系统的 Chat Messages
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的问答助手。请完全依据提供的参考背景信息回答用户问题。如果背景信息中没有提到，请明确告知。回答要求简洁准确。",
        },
        {
            "role": "user",
            "content": f"【背景信息】\n{context_text}\n\n【用户问题】\n{query}",
        },
    ]

    # 套用模型专属对话模板
    prompt = tokenizer_generation.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer_generation(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]

    # 推理生成
    with torch.no_grad():
        output_sequences = model_generation.generate(
            input_ids,
            max_new_tokens=100,
            temperature=0.3,  # 低温度保证事实准确性
            top_p=0.8,
            do_sample=True,
            pad_token_id=tokenizer_generation.eos_token_id,
        )

    # 截取新生成的 Token 并解码
    new_tokens = output_sequences[0][input_ids.shape[-1] :]
    generated_answer = tokenizer_generation.decode(
        new_tokens, skip_special_tokens=True
    )
    return generated_answer.strip()


# RAG 完整协同 Pipeline
def RAG_pipeline(query):
    print(f"\n[用户问题]: {query}")
    print("=" * 50)

    # Step 1: 检索
    contexts = retrieve_context(query, top_k=2)
    print("[检索得到的上下文]:")
    for i, context in enumerate(contexts, 1):
        print(f"  {i}. {context}")
    print("-" * 50)

    # Step 2: 生成
    answer = generate_answer(contexts, query)
    return answer


# ==========================================
# 4. 测试系统
# ==========================================
query_text = "自然语言处理有什么用？"
answer = RAG_pipeline(query_text)

print(f"[最终生成的回答]:\n{answer}")
