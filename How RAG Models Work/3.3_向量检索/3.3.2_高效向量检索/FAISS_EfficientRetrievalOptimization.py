import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像加速

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. 初始化模型
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

# 2. 模拟数据集
documents = [
    "AI is transforming industries.",
    "Machine learning helps computers learn from data.",
    "Natural language processing enables machines to understand language.",
    "Deep learning is part of machine learning.",
    "Data science allows data-driven decisions.",
]

# 生成文档嵌入（开启归一化）
doc_embeddings = model.encode(documents, normalize_embeddings=True)


# ----------------------------------------------------
# 索引类型 1：基础暴力搜索索引 (Flat Index)
# ----------------------------------------------------
def create_basic_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


# ----------------------------------------------------
# 索引类型 2：倒排聚类索引 (IVF Index)
# ----------------------------------------------------
def create_clustered_index(embeddings, n_clusters=2):
    dimension = embeddings.shape[1]
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, n_clusters, faiss.METRIC_L2)

    index.train(embeddings)  # 训练聚类中心
    index.add(embeddings)
    index.nprobe = 2  # 核心设置：查询时搜索最近的 2 个聚类桶（提升召回率）
    return index


# ----------------------------------------------------
# 索引类型 3：乘积量化压缩索引 (PQ Index)
# ----------------------------------------------------
def create_quantized_index(embeddings):
    dimension = embeddings.shape[1]
    m = 8  # 子向量数量 (384 / 8 = 48)

    # 动态根据当前样本数量设定 nbits，防止样本数小于聚类中心数报错
    num_samples = embeddings.shape[0]
    if num_samples < 256:
        nbits = 2  # 2^2 = 4 个聚类中心，适用于小测试集
    else:
        nbits = 8  # 2^8 = 256 个聚类中心，适用于生产级大数据集

    index = faiss.IndexPQ(dimension, m, nbits)
    index.train(embeddings)
    index.add(embeddings)
    return index


# 检索通用函数
def search_index(query_text, index, top_k=3):
    query_embedding = model.encode([query_text], normalize_embeddings=True)
    distances, indices = index.search(query_embedding, top_k)
    results = [(documents[i], distances[0][j]) for j, i in enumerate(indices[0])]
    return results


# ----------------------------------------------------
# 测试查询
# ----------------------------------------------------
query_text = "How does machine learning work?"

print("1. 基础索引 (IndexFlatL2) 结果:")
basic_index = create_basic_index(doc_embeddings)
for doc, dist in search_index(query_text, basic_index):
    print(f"   文档: {doc}, 距离: {dist:.4f}")

print("\n2. 聚类索引 (IndexIVFFlat) 结果:")
clustered_index = create_clustered_index(doc_embeddings, n_clusters=2)
for doc, dist in search_index(query_text, clustered_index):
    print(f"   文档: {doc}, 距离: {dist:.4f}")

print("\n3. 量化索引 (IndexPQ) 结果:")
quantized_index = create_quantized_index(doc_embeddings)
for doc, dist in search_index(query_text, quantized_index):
    print(f"   文档: {doc}, 距离: {dist:.4f}")
