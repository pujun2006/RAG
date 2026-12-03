import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Step 1: 加载数据集
data = {
    "document_id": [1, 2, 3, 4, 5],
    "text": [
        "Python编程的入门指南。",
        "深度学习中的图像分类应用。",
        "数据分析工具的使用方法。",
        "自然语言处理的基础技术。",
        "机器学习的模型评估方法。",
    ],
}
df = pd.DataFrame(data)
print("=== 原始数据 ===")
print(df)

# Step 2: 修正点 1 - 使用支持中文的通用 Embedding 模型
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

# 修正点 2 - 批处理（Batch）生成向量，并开启 normalize_embeddings 方便计算余弦相似度
print("\n正在生成中文文本嵌入向量...")
embeddings_matrix = model.encode(
    df["text"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,  # 单位化向量，配合内积计算即为余弦相似度
).astype("float32")

df["embedding"] = list(embeddings_matrix)

# Step 3: 将嵌入向量存储到 FAISS 向量数据库
dimension = embeddings_matrix.shape[1]

# 修正点 3 - 改用点积索引（IndexFlatIP），配合归一化向量可直接得到【余弦相似度得分】
index = faiss.IndexFlatIP(dimension)
index.add(embeddings_matrix)

print("\n向量数据库中已存储的嵌入数量：", index.ntotal)

# Step 4: 检索测试
query_text = "如何开始学习Python编程？"

# 查询向量也要归一化
query_embedding = model.encode(
    [query_text], normalize_embeddings=True
).astype("float32")

# 检索最相似的 3 个文档
k = 3
similarities, indices = index.search(query_embedding, k)

print(f"\n查询文本: '{query_text}'")
print("\n最相似的文档 ID 及相似度得分（余弦相似度：越接近 1 越相似）:")
for i in range(k):
    idx = indices[0][i]
    doc_id = df["document_id"][idx]
    score = similarities[0][i]
    print(
        f"Top {i+1} - 文档 ID {doc_id} | 相似度得分: {score:.4f} | 内容: {df['text'][idx]}"
    )

# Step 5 & 6: 索引持久化保存与重新加载验证
faiss.write_index(index, "vector_index.faiss")
print("\n向量索引已成功保存为 'vector_index.faiss'")

loaded_index = faiss.read_index("vector_index.faiss")
loaded_similarities, loaded_indices = loaded_index.search(query_embedding, k)

print("\n=== 使用重新加载后的 FAISS 索引验证检索逻辑 ===")
for i in range(k):
    idx = loaded_indices[0][i]
    doc_id = df["document_id"][idx]
    score = loaded_similarities[0][i]
    print(
        f"Top {i+1} - 文档 ID {doc_id} | 相似度得分: {score:.4f} | 内容: {df['text'][idx]}"
    )

