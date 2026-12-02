import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 镜像加速

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# -------------------------------------------------------------
# Step 1: 准备真实文档文本数据（而非仅 ID）
# -------------------------------------------------------------
documents = [
    "糖尿病患者饮食应以高纤维、低升糖指数（GI）食物为主，如粗粮和蔬菜。",
    "定期监测血糖并保持适量运动是管理二型糖尿病的关键措施。",
    "高血压患者需要控制钠盐摄入，每天建议不超过 5 克。",
    "合理的少食多餐策略有助于糖尿病患者平稳餐后血糖波动。"
]

query_text = "如何管理糖尿病的饮食？"

# -------------------------------------------------------------
# Step 2: 加载【专用的 Embedding 模型】与构建 FAISS 索引
# -------------------------------------------------------------
# 1. 检索端：使用专门的句向量模型
embed_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embed_model = SentenceTransformer(embed_model_name)

# 2. 对文档提取向量并构建索引
doc_embeddings = embed_model.encode(documents, normalize_embeddings=True).astype("float32")
dimension = doc_embeddings.shape[1]  # 自动获取向量真实维度 (384维)

index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)
print(f"FAISS 索引已构建完成，维度：{dimension}，包含向量数：{index.ntotal}")

# -------------------------------------------------------------
# Step 3: 加载【支持中文的生成大模型】
# -------------------------------------------------------------
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
gen_model = AutoModelForCausalLM.from_pretrained(gen_model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
gen_model.to(device)


# -------------------------------------------------------------
# Step 4: 检索与生成函数实现
# -------------------------------------------------------------
def get_query_embedding(text):
    # 正确做法：使用 Embedding 模型提取查询向量
    embedding = embed_model.encode([text], normalize_embeddings=True).astype("float32")
    return embedding


def retrieve_context(query_embedding, top_k=2):
    distances, indices = index.search(query_embedding, top_k)
    # 正确做法：根据检索出的索引返回【实际文档文本】
    retrieved_docs = [documents[idx] for idx in indices[0]]
    return retrieved_docs


def generate_answer(query, context_list):
    # 将检索到的真实文本拼接为上下文
    context_str = "\n".join([f"- {doc}" for doc in context_list])

    messages = [
        {"role": "system", "content": "你是一个专业的健康助手，请根据背景信息准确回答用户问题。"},
        {"role": "user", "content": f"【背景信息】\n{context_str}\n\n【用户问题】\n{query}"}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = gen_model.generate(
            **inputs,
            max_new_tokens=100,  # 控制新生成的 token 数量
            temperature=0.3,
            do_sample=True
        )

    # 解码并切掉输入 Prompt，仅保留生成的回答
    new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()


# -------------------------------------------------------------
# Step 5: 执行完整 RAG 流程
# -------------------------------------------------------------
query_embedding = get_query_embedding(query_text)
context_list = retrieve_context(query_embedding, top_k=2)
answer = generate_answer(query_text, context_list)

print(f"\n[用户查询]: {query_text}")
print(f"[检索到的上下文]:\n{context_list}")
print(f"[生成的回答]:\n{answer}")
