import faiss
import numpy as np

# 设置随机种子以保证结果可复现
np.random.seed(42)

# 1. 基础配置
dimension = 128  # 向量维度（需能被 PQ 的子向量数 16 整除）
num_vectors = 100000  # 示例数据集大小
data_vectors = np.random.rand(num_vectors, dimension).astype("float32")

# 查询向量
query_vector = np.random.rand(1, dimension).astype("float32")
k = 5  # 查询 Top-K 数量

# =============================================================
# Step 1: 构建多级索引（倒排聚类 + 产品量化 IVF-PQ）
# =============================================================
print("--- Step 1: 构建多级索引 (IndexIVFPQ) ---")
num_clusters = 1000  # 倒排聚类桶数量

# 使用工厂函数创建 IVF1000,PQ16（128维 / 16 = 8维/子向量，默认 8bits 编码）
index_ivf_pq = faiss.index_factory(dimension, f"IVF{num_clusters},PQ16")

# 训练与添加向量
index_ivf_pq.train(data_vectors)
index_ivf_pq.add(data_vectors)
print(f"多级索引已成功创建，添加向量总数: {index_ivf_pq.ntotal}")

# 设置 nprobe 参数控制检索的分区数（越大召回率越高，耗时微增）
index_ivf_pq.nprobe = 20

# 执行检索
distances_pq, indices_pq = index_ivf_pq.search(query_vector, k)
print("\n多级索引查询结果（Top 5 近似最近邻）：")
for i in range(k):
    print(f"向量索引: {indices_pq[0][i]:<6} 距离: {distances_pq[0][i]:.4f}")

# =============================================================
# Step 2: 使用 FAISS 原生 IndexShards 构建分片索引
# =============================================================
print("\n" + "=" * 50)
print("--- Step 2: 使用原生 IndexShards 构建分片索引 ---")

num_shards = 4
shard_size = num_vectors // num_shards

# 修正点：以位置参数 (dimension, threaded, successive_ids) 实例化，避免 keyword 报错
# True, True 分别代表：启用多线程并行查询、自动为分片按顺序连续分配全局 ID
shards_index = faiss.IndexShards(dimension, True, True)

# 构建各个分片并加入总分片索引
for i in range(num_shards):
    # 划分当前分片的数据集
    shard_data = data_vectors[i * shard_size : (i + 1) * shard_size]

    # 为每个分片构建独立的 IVF 索引（每个分片分 250 个桶）
    sub_index = faiss.index_factory(dimension, "IVF250,Flat")
    sub_index.train(shard_data)
    sub_index.add(shard_data)
    sub_index.nprobe = 10

    # 将子索引挂载到 IndexShards 分片容器中
    shards_index.add_shard(sub_index)
    print(f"分片 {i+1} 已成功加载，包含子向量数: {sub_index.ntotal}")

# 对分片容器统一发起查询，FAISS 底层会自动并行查询各分片并归并全局 Top-K
distances_shards, indices_shards = shards_index.search(query_vector, k)

print("\n原生分片索引查询结果（Top 5 全局最近邻）：")
for i in range(k):
    print(
        f"全局向量索引: {indices_shards[0][i]:<6} 距离: {distances_shards[0][i]:.4f}"
    )
