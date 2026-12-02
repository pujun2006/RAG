import faiss
import numpy as np

# 设置随机种子
np.random.seed(42)

# 修正点 1：将维度设为 128，保证能被 PQ 的子向量数量 (4) 整除
dimension = 128
num_vectors = 10000

data_vectors = np.random.rand(num_vectors, dimension).astype("float32")
query_vector = np.random.rand(1, dimension).astype("float32")

# -------------------------------------------------------------
# Step 1: 精确平面索引（IndexFlatL2）
# -------------------------------------------------------------
print("--- 1. 构建平面索引 (IndexFlatL2) ---")
index_flat = faiss.IndexFlatL2(dimension)
index_flat.add(data_vectors)
print(f"平面索引中的向量数量: {index_flat.ntotal}")

k = 5
distances_flat, indices_flat = index_flat.search(query_vector, k)
print("平面索引查询结果（Top 5 真实最近邻）：")
for i in range(k):
    print(f"向量索引: {indices_flat[0][i]:<5} 距离: {distances_flat[0][i]:.4f}")

# -------------------------------------------------------------
# Step 2: 倒排聚类索引（IndexIVFFlat）
# -------------------------------------------------------------
print("\n--- 2. 构建倒排索引 (IndexIVFFlat) ---")
num_clusters = 100
quantizer = faiss.IndexFlatL2(dimension)
index_ivf = faiss.IndexIVFFlat(quantizer, dimension, num_clusters)

index_ivf.train(data_vectors)  # IVF 必须先聚类训练
index_ivf.add(data_vectors)
print(f"倒排索引中的向量数量: {index_ivf.ntotal}")

index_ivf.nprobe = 10  # 搜寻最近的 10 个桶
distances_ivf, indices_ivf = index_ivf.search(query_vector, k)
print("倒排索引查询结果（Top 5 近似最近邻）：")
for i in range(k):
    print(f"向量索引: {indices_ivf[0][i]:<5} 距离: {distances_ivf[0][i]:.4f}")

# -------------------------------------------------------------
# Step 3: 产品量化压缩索引（IndexPQ）
# -------------------------------------------------------------
print("\n--- 3. 构建产品量化索引 (IndexPQ) ---")
m = 4  # 将 128 维切分为 4 个子向量，每个子向量 32 维 (128 % 4 == 0)
nbits = 8  # 每个子向量用 8 个 bit 表示（即 256 个聚类中心），这是最标准的配置

index_pq = faiss.IndexPQ(dimension, m, nbits)
index_pq.train(data_vectors)  # PQ 必须先训练码本
index_pq.add(data_vectors)
print(f"产品量化索引中的向量数量: {index_pq.ntotal}")

distances_pq, indices_pq = index_pq.search(query_vector, k)
print("产品量化索引查询结果（Top 5 高度压缩近似）：")
for i in range(k):
    print(f"向量索引: {indices_pq[0][i]:<5} 距离: {distances_pq[0][i]:.4f}")
