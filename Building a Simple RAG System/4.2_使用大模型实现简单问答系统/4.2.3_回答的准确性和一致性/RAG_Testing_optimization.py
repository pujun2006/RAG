import os
# 1. 配置国内 Hugging Face 镜像加速
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import faiss
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

print("正在加载系统资源...")

# -------------------------------------------------------------
# Step 1: 加载 FAISS 索引与数据（使用 .pkl 文件保持向量类型）
# -------------------------------------------------------------
index = faiss.read_index("faiss_index_file.index")
print(f"FAISS 索引加载成功，维度为 {index.d}，包含 {index.ntotal} 条向量。")

# 使用 Pickle 格式读取完整数据框
data_file = "preprocessed_data_with_embeddings.pkl"
df = pd.read_pickle(data_file)

# -------------------------------------------------------------
# Step 2: 加载【检索】与【生成】双模型
# -------------------------------------------------------------
# 1. 检索模型：必须使用建库时相同的嵌入模型（以句向量模型为例）
embedding_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = SentenceTransformer(embedding_model_name)

# 2. 生成模型：选用支持中文指令跟随的生成大模型
generation_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(generation_model_name)
generation_model = AutoModelForCausalLM.from_pretrained(generation_model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
generation_model.to(device)
print("生成模型加载成功，设备：", device)

# -------------------------------------------------------------
# Step 3: 优化检索与生成模块
# -------------------------------------------------------------
def retrieve_optimized_context(query_text, top_k=2):
    """
    使用专门的嵌入模型提取向量，并在 FAISS 中搜索 Top-K 上下文
    """
    # 生成查询向量（保证维度一致并转换为 float32 矩阵）
    query_embedding = embedding_model.encode([query_text], normalize_embeddings=True)
    query_embedding = query_embedding.astype("float32")

    # 执行检索
    distances, indices = index.search(query_embedding, top_k)

    # 提取多条相似上下文并组合
    similar_contexts = df.iloc[indices[0]]["clean_text"].tolist()
    combined_context = "\n".join([f"- {ctx}" for ctx in similar_contexts])
    return combined_context

def generate_optimized_answer(
    query, context, max_new_tokens=100, temperature=0.3, top_p=0.9, repetition_penalty=1.1
):
    """
    使用中文生成大模型根据对话模板生成优化回答
    """
    # 组装标准的对话 Template
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的健康咨询助手。请根据提供的背景信息简洁准确地回答用户问题，切勿自行编造内容。",
        },
        {
            "role": "user",
            "content": f"【背景信息】\n{context}\n\n【用户问题】\n{query}",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    # 调用大模型生成回答
    with torch.no_grad():
        output = generation_model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,  # 控制新生成部分的长度
            temperature=temperature,        # 控制随机性
            top_p=top_p,                    # 核采样阈值
            repetition_penalty=repetition_penalty, # 重复惩罚
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 截取并仅解码新生成的 Token（截掉输入的 Prompt）
    new_tokens = output[0][input_ids.shape[-1] :]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()

# -------------------------------------------------------------
# Step 4: 集成问答系统与测试
# -------------------------------------------------------------
def qa_optimized_system(query_text):
    print(f"\n[用户查询]: {query_text}")
    print("=" * 60)

    # 1. 优化检索模块获取上下文
    context = retrieve_optimized_context(query_text, top_k=2)
    print(f"[检索到的背景上下文]:\n{context}")
    print("-" * 60)

    # 2. 生成模块生成答案
    answer = generate_optimized_answer(query_text, context)
    print(f"[生成的回答]:\n{answer}")
    return answer

# 测试查询
sample_query = "糖尿病患者如何管理饮食？"
qa_optimized_system(sample_query)
