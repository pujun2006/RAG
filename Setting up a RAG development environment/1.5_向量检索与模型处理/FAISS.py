import faiss
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# 1. 加载专门针对语义相似度与向量检索微调的模型
model_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# 2. 准备文档库数据
documents = [
    "Artificial intelligence is transforming the world.",
    "FAISS is a library for efficient similarity search.",
    "Transformers library provides state-of-the-art NLP models.",
    "RAG combines retrieval and generation for better answers.",
    "Machine learning enables computers to learn from data."
]


# 3. 改进的文本向量化函数（带 Attention Mask 掩码，排除 [PAD] 填充字符干扰）
def get_sentence_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)

    # 提取隐藏层与掩码，进行带掩码的加权平均 (Mean Pooling)
    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs['attention_mask'].unsqueeze(-1)

    sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
    sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)

    embedding = (sum_embeddings / sum_mask).detach().numpy()
    return embedding


# 4. 向量归一化函数（使 L2 距离缩放到 0~2 之间，更易于解读）
def normalize_vectors(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)


# 5. 将文档库生成向量并归一化
doc_embeddings = np.array([get_sentence_embedding(doc)[0] for doc in documents])
doc_embeddings = normalize_vectors(doc_embeddings)

# 6. 构建 FAISS 索引并添加文档向量
dimension = doc_embeddings.shape[1]  # 模型特征维度（all-MiniLM-L6-v2 为 384）
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

# 7. 模拟用户查询
query = "What is FAISS?"
query_embedding = get_sentence_embedding(query)
query_embedding = normalize_vectors(query_embedding)

# 8. 执行向量检索
k = 2  # 获取最相似的前 k 个结果
distances, indices = index.search(query_embedding, k)

# 9. 打印输出结果
print("查询文本:", query)
print("-" * 50)
for i, idx in enumerate(indices[0]):
    print(f"Top-{i + 1} 最相似文档: {documents[idx]}")
    print(f"       L2 距离: {distances[0][i]:.4f}\n")
