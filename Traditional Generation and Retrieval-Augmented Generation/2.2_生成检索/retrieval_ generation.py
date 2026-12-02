import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 加载支持中文的 Embedding 模型（语义向量）与 LLM（生成模型）
embed_model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
model_name = "Qwen/Qwen2.5-0.5B-Instruct"  # 也可替换为其他轻量中文模型

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype="auto", device_map="auto"
)

# 2. 示例文档集
documents = [
    "人工智能领域的进步推动了各个行业的发展。",
    "深度学习模型通过神经网络结构实现了图像、语音等数据的识别。",
    "自然语言处理为计算机理解和生成语言提供了支持。",
    "机器学习让计算机能够在数据中发现模式。",
]

# 3. 编码文档并进行 L2 归一化（使得内积计算等价于余弦相似度）
doc_embeddings = embed_model.encode(documents, normalize_embeddings=True)

# 4. 建立 FAISS 索引 (使用 IndexFlatIP 计算余弦相似度)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings.astype("float32"))


def retrieve_docs(query, top_k=2):
    query_vector = embed_model.encode([query], normalize_embeddings=True)
    _, indices = index.search(query_vector.astype("float32"), top_k)
    return [documents[i] for i in indices[0]]


def ask_question(query):
    retrieved_docs = retrieve_docs(query)
    context = "\n".join(retrieved_docs)

    # 使用标准 Prompt 模板组织输入
    prompt = f"基于以下参考信息回答问题：\n【参考信息】\n{context}\n\n【问题】\n{query}\n\n【回答】"

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,  # 控制新生成的 token 数量
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    # 只解码新增生成的文本内容，去除 Prompt 部分
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(
        outputs[0][input_length:], skip_special_tokens=True
    )
    return response


# 测试问答系统
question = "深度学习的应用有哪些？"
answer = ask_question(question)
print("回答:\n", answer)
