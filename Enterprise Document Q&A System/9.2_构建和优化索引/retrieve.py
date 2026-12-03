import faiss
import numpy as np

# ==============================================================================
# Step 1: 加载数据
# ==============================================================================
embeddings = np.load("embeddings.npy").astype("float32")
doc_ids = np.load("doc_ids.npy").astype("int64")  # 强制转为 int64 适合 FAISS ID

num_vectors, dimension = embeddings.shape
print(f"数据加载完成，向量总数: {num_vectors}, 向量维度: {dimension}")

# ==============================================================================
# Step 2: 索引方式 1 —— 暴力精确检索 (IndexFlatL2)
# 支持配合 IndexIDMap 绑定自定义的 doc_id
# ==============================================================================
flat_index = faiss.IndexFlatL2(dimension)
index_flat = faiss.IndexIDMap(
    flat_index
)  # 修正 1：显式绑定业务 doc_id，防止索引错位
index_flat.add_with_ids(embeddings, doc_ids)

print(f"IndexFlatL2 索引构建完成，已包含向量数: {index_flat.ntotal}")

# ==============================================================================
# Step 3: 索引方式 2 —— 倒排聚类检索 (IndexIVFFlat)
# ==============================================================================
# 修正 2：针对小数据集增加安全防护。如果数据集 < 100 条，IVF 的聚类簇数 nlist 强制设为 1，或者建议直接用 Flat
if num_vectors < 100:
    nlist = 1
    print("【提示】数据量较小，nlist 自动设置为 1 以防止聚类崩溃。")
else:
    nlist = int(np.sqrt(num_vectors))

quantizer = faiss.IndexFlatL2(dimension)
ivf_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
index_ivf = faiss.IndexIDMap(ivf_index)  # 同样绑定 ID

# 训练并添加数据
index_ivf.train(embeddings)
index_ivf.add_with_ids(embeddings, doc_ids)

# 修正 3：设置搜索时探索的聚类簇数量 (nprobe)，平衡检索速度与召回率
faiss.downcast_index(index_ivf.index).nprobe = min(5, nlist)

print(f"IndexIVFFlat 索引构建完成，聚类簇数 (nlist): {nlist}")

# ==============================================================================
# Step 4: 执行检索测试
# ==============================================================================
query_vector = embeddings[0].reshape(1, -1)
k = min(3, num_vectors)  # 检索前 k 个结果（不大于总样本数）

print("\n" + "=" * 45)
# 1. 使用 IndexFlatL2 检索
D_flat, I_flat = index_flat.search(query_vector, k)
print("【使用 IndexFlatL2 检索结果】:")
for i in range(k):
    print(f"  ├─ 匹配文档 ID: {I_flat[0][i]}, L2 距离: {D_flat[0][i]:.4f}")

print("\n" + "=" * 45)
# 2. 使用 IndexIVFFlat 检索
D_ivf, I_ivf = index_ivf.search(query_vector, k)
print("【使用 IndexIVFFlat 检索结果】:")
for i in range(k):
    print(f"  ├─ 匹配文档 ID: {I_ivf[0][i]}, L2 距离: {D_ivf[0][i]:.4f}")
