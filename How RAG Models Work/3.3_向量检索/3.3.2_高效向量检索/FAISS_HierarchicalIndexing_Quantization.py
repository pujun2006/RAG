import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像加速

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. 初始化模型（修正模型名称为 L6-v2）
model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

# 文档数据集
documents = [
    "Artificial intelligence is the simulation of human intelligence.",
    "Machine learning is a subset of artificial intelligence.",
    "Natural language processing allows machines to interpret text.",
    "Deep learning enables machines to perform complex tasks.",
    "Data science uses statistical methods to extract knowledge.",
]

# 生成文档嵌入（推荐开启归一化）
doc_embeddings = model.encode(documents, normalize_embeddings=True)


# 2. 倒排乘积量化索引（IndexIVFPQ）构造函数
def create_optimized_index(embeddings):
    num_samples, dimension = embeddings.shape

    # 聚类桶数量 (nlist)
    n_clusters = 2 if num_samples < 100 else 100

    # 子向量切分数量 m (384 维可被 8 整除，384 / 8 = 48)
    m = 8

    # 量化比特数 nbits (2^nbits 为子质心数，训练样本数必须 >= 2^nbits)
    if num_samples < 256:
        nbits = 2  # 2^2 = 4 个子质心，适配当前 5 条数据小样本
    else:
        nbits = 8  # 2^8 = 256 个子质心，适用于生产大数据集

    # 构建 IndexIVFPQ
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFPQ(quantizer, dimension, n_clusters, m, nbits)

    # 训练与添加数据
    index.train(embeddings)
    index.add(embeddings)

    # 核心参数设置：查询时检索最近的 nprobe 个桶（平衡速度与召回率）
    index.nprobe = 2
    return index


# 3. 检索函数
def optimized_search(query_text, index, top_k=3):
    query_embedding = model.encode([query_text], normalize_embeddings=True)
    distances, indices = index.search(query_embedding, top_k)
    results = [(documents[i], distances[0][j]) for j, i in enumerate(indices[0])]
    return results


# 执行测试
query_text = "What is artificial intelligence?"
optimized_index = create_optimized_index(doc_embeddings)
optimized_results = optimized_search(query_text, optimized_index)

print("优化索引 (IndexIVFPQ) 结果:")
for doc, dist in optimized_results:
    print(f"文档: {doc}, 距离: {dist:.4f}")
