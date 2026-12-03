import time
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. 构造示例语料库（建议实际评测时扩充至数百~数千条同领域文本）
base_texts = [
    "Python编程的入门指南与基础语法。",
    "深度学习中的图像分类应用与基本原理。",
    "数据分析常见工具及使用方法。",
    "自然语言处理的基础技术与分词。",
    "机器学习的模型评估方法与交叉验证。",
    "卷积神经网络在计算机视觉中的特征提取。",
    "Pandas与NumPy在结构化数据处理中的实践。",
    "Transformer架构与注意力机制的核心思想。",
    "过拟合与正则化在监督学习中的作用。",
    "使用FastAPI与Docker部署机器学习推理服务。",
]

# 若样本量较少，可通过同领域变体扩充，确保训练样本充足且与检索向量同分布
expanded_texts = []
for i in range(40):
    t = base_texts[i % len(base_texts)]
    expanded_texts.append(f"{t}（补充说明 #{i + 1}）")

df = pd.DataFrame({
    "document_id": np.arange(1001, 1001 + len(expanded_texts)),
    "text": expanded_texts,
})

# 2. 编码文档与查询向量（BGE 配合归一化向量 + 内积 IP 等价于余弦相似度）
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
doc_embeddings = model.encode(
    df["text"].tolist(),
    normalize_embeddings=True,
    batch_size=32,
    show_progress_bar=False,
).astype("float32")

n_docs, d = doc_embeddings.shape  # BGE-small-zh-v1.5 维度为 384

query_texts = [
    "如何学习Python编程？",
    "图像分类的基本原理",
    "数据分析的工具",
    "如何防止模型过拟合？",
]
query_embeddings = model.encode(
    query_texts,
    normalize_embeddings=True,
    show_progress_bar=False,
).astype("float32")

k = 3


def compute_recall_at_k(gt_indices: np.ndarray, pred_indices: np.ndarray, k_val: int) -> float:
    """计算相对于精确检索 Ground Truth 的平均 Recall@K。"""
    recalls = []
    for gt_row, pred_row in zip(gt_indices, pred_indices):
        gt_set = set(gt_row[:k_val])
        gt_set.discard(-1)
        if not gt_set:
            continue
        pred_set = set(pred_row[:k_val])
        pred_set.discard(-1)
        recalls.append(len(gt_set & pred_set) / len(gt_set))
    return float(np.mean(recalls)) if recalls else 0.0


def benchmark_search(index, q_emb: np.ndarray, k_val: int, repeats: int = 20):
    """测量平均单次批量查询耗时（毫秒）。"""
    # 预热一次，避免首次调用初始化干扰计时
    distances, indices = index.search(q_emb, k_val)
    start = time.perf_counter()
    for _ in range(repeats):
        distances, indices = index.search(q_emb, k_val)
    elapsed_ms = ((time.perf_counter() - start) / repeats) * 1000
    return distances, indices, elapsed_ms


# 3. 基线：精确内积检索 (IndexFlatIP)
flat_index = faiss.IndexFlatIP(d)
flat_index.add(doc_embeddings)
gt_distances, gt_indices, flat_ms = benchmark_search(flat_index, query_embeddings, k)

print("=== 基线: IndexFlatIP (精确检索) ===")
print(f"平均查询耗时: {flat_ms:.3f} ms | Recall@{k}: 1.0000")

# 4. 量化索引：IVFPQ（使用同分布语料训练）
# 注意：实际生产中 nlist 通常建议每桶至少有数十~数百条向量，训练样本应充分覆盖目标分布
nlist = min(8, max(2, n_docs // 5))
m = 8      # 384 能被 8 整除，每个子向量 48 维
nbits = 8  # 每个子空间 2^8 = 256 个聚类中心

quantizer = faiss.IndexFlatIP(d)
ivfpq_index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)

# 用真实同分布向量训练（若语料库很大，可抽样如 5000~50000 条做 train）
ivfpq_index.train(doc_embeddings)
ivfpq_index.add(doc_embeddings)

print("\n=== Step 1: IVFPQ 检索参数 (nprobe) 对比 ===")
for nprobe in [1, 2, 4]:
    ivfpq_index.nprobe = min(nprobe, nlist)
    pq_dists, pq_idxs, pq_ms = benchmark_search(ivfpq_index, query_embeddings, k)
    recall = compute_recall_at_k(gt_indices, pq_idxs, k)
    print(f"nprobe={ivfpq_index.nprobe} | 平均耗时: {pq_ms:.3f} ms | Recall@{k}: {recall:.4f}")

# 展示 nprobe 最大档位下第一条查询的详细结果
ivfpq_index.nprobe = min(4, nlist)
pq_dists, pq_idxs, _ = benchmark_search(ivfpq_index, query_embeddings, k, repeats=1)
print(f"\n示例查询: '{query_texts[0]}' (IVFPQ)")
for rank in range(k):
    idx = pq_idxs[0][rank]
    if idx != -1:
        row = df.iloc[idx]
        print(
            f"  Top {rank + 1} | doc_id={row['document_id']} | "
            f"score={pq_dists[0][rank]:.4f} | text={row['text']}"
        )

# 5. 分片检索：IndexShards + IndexIDMap
print("\n=== Step 2: IndexShards + IndexIDMap 分片检索 ===")
num_shards = 2
shard_index = faiss.IndexShards(d, threaded=True, successive_add=False)
shard_index.metric_type = faiss.METRIC_INNER_PRODUCT

chunk_size = (n_docs + num_shards - 1) // num_shards
for s_idx in range(num_shards):
    start = s_idx * chunk_size
    end = min(start + chunk_size, n_docs)
    if start >= end:
        continue

    sub_vectors = doc_embeddings[start:end]
    sub_ids = np.arange(start, end, dtype=np.int64)

    sub_flat = faiss.IndexFlatIP(d)
    sub_id_map = faiss.IndexIDMap(sub_flat)
    sub_id_map.add_with_ids(sub_vectors, sub_ids)
    shard_index.add_shard(sub_id_map)

shard_dists, shard_idxs, shard_ms = benchmark_search(shard_index, query_embeddings, k)
shard_recall = compute_recall_at_k(gt_indices, shard_idxs, k)
print(f"分片数={num_shards} | 平均耗时: {shard_ms:.3f} ms | Recall@{k}: {shard_recall:.4f}")

for q_i, q_text in enumerate(query_texts):
    print(f"\n查询: '{q_text}'")
    for rank in range(k):
        global_idx = int(shard_idxs[q_i][rank])
        if 0 <= global_idx < len(df):
            row = df.iloc[global_idx]
            print(
                f"  Top {rank + 1} | doc_id={row['document_id']} | "
                f"score={shard_dists[q_i][rank]:.4f} | text={row['text']}"
            )
        else:
            print(f"  Top {rank + 1} | 无效或越界索引: {global_idx}")
