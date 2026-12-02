import os

# 1. 优先配置国内 Hugging Face 镜像加速，解决网络连接与 401 报错问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import faiss
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

print("正在加载系统资源...")

# -------------------------------------------------------------
# Step 1: 加载 FAISS 向量数据库与数据集
# -------------------------------------------------------------
# 加载 FAISS 索引
index = faiss.read_index("faiss_index_file.index")
print(f"成功加载 FAISS 索引，当前索引包含 {index.ntotal} 条向量。")

# 使用 .pkl 文件读取预处理数据（完整保留文本和数据结构）
data_file = "preprocessed_data_with_embeddings.pkl"
df = pd.read_pickle(data_file)

# -------------------------------------------------------------
# Step 2: 加载【检索】与【生成】模型
# -------------------------------------------------------------
# 1. 检索端：必须使用建库时相同的嵌入模型！
embedding_model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 2. 生成端：选用支持中文指令跟随的生成大模型
generation_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(generation_model_name)
generation_model = AutoModelForCausalLM.from_pretrained(generation_model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
generation_model.to(device)
print(f"生成模型加载完成，运行设备: {device}")


# -------------------------------------------------------------
# Step 3: 定义标准 RAG 核心模块
# -------------------------------------------------------------
def retrieve_context(query_text, top_k=1):
    """
    检索模块：使用专用的 Embedding 模型生成向量，并在 FAISS 中检索相关文档
    """
    # 1. 生成查询的向量（归一化保持距离一致）
    query_embedding = embedding_model.encode([query_text], normalize_embeddings=True)

    # 2. 在 FAISS 索引中搜索
    distances, indices = index.search(query_embedding, top_k)

    # 3. 提取对应的文本内容
    similar_contexts = df.iloc[indices[0]]['clean_text'].tolist()
    return similar_contexts


def generate_answer(query, contexts):
    """
    生成模块：组装对话模板，调用大模型生成回答
    """
    context_text = "\n".join([f"- {c}" for c in contexts])

    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的健康咨询助手。请严格根据提供的【背景信息】准确简明地回答【用户问题】，不要捏造信息。",
        },
        {
            "role": "user",
            "content": f"【背景信息】\n{context_text}\n\n【用户问题】\n{query}",
        },
    ]

    # 套用模型专属 Chat Template
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    # 生成回答
    with torch.no_grad():
        outputs = generation_model.generate(
            input_ids,
            max_new_tokens=150,  # 控制新增长度，防止截断
            temperature=0.3,  # 低温度降低幻觉
            top_p=0.8,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 解码并提取新生成的 token（切掉输入的 Prompt 自身）
    new_tokens = outputs[0][input_ids.shape[-1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()


# -------------------------------------------------------------
# Step 4: 完整问答系统流水线
# -------------------------------------------------------------
def qa_system(query_text):
    print(f"\n[用户查询]: {query_text}")
    print("=" * 60)

    # 1. 检索上下文
    contexts = retrieve_context(query_text, top_k=1)
    print(f"[检索到的背景信息]:\n  {contexts[0]}")
    print("-" * 60)

    # 2. 生成最终回答
    answer = generate_answer(query_text, contexts)
    print(f"[最终生成的回答]:\n{answer}")
    return answer


# -------------------------------------------------------------
# Step 5: 测试完整问答系统
# -------------------------------------------------------------
sample_query = "糖尿病患者如何管理饮食？"
qa_system(sample_query)
