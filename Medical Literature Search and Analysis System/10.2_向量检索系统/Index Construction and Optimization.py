import faiss
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer

# ==============================================================================
# Step 1: 加载预训练 Embedding 模型与分词器
# ==============================================================================
print("正在加载语言模型...")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModel.from_pretrained("distilbert-base-uncased")


def generate_embedding(text):
    """生成单条文本的 768 维特征向量"""
    inputs = tokenizer(
        text, return_tensors="pt", truncation=True, max_length=512
    )
    outputs = model(**inputs)
    # 取 [CLS] 位置的向量作为句特征
    embedding = outputs.last_hidden_state[:, 0, :].detach().numpy().flatten()
    return embedding


# ==============================================================================
# Step 2: 构建测试数据集 (包含 120 条文档)
# ==============================================================================
print("正在生成测试数据集与文本向量...")
mock_data = [
    {
        "id": f"MED-{i}",
        "title": f"Medical Research Title {i}",
        "abstract": (
            "Advanced research methods in diabetes care and cancer immunotherapy."
            if i % 2 == 0
            else "Developments in cardiology and cardiovascular treatment techniques."
        ),
    }
    for i in range(120)
]
cleaned_df = pd.DataFrame(mock_data)

# 批量提取向量并追加到 DataFrame 中
embeddings_list = [generate_embedding(text) for text in cleaned_df["abstract"]]
cleaned_df["embedding"] = embeddings_list

# 转为 FAISS 要求的 float32 类型的 2D Numpy 数组
embeddings = np.array(cleaned_df["embedding"].tolist()).astype("float32")
num_samples, embedding_dim = embeddings.shape

print(f"数据处理完成！总文档数: {num_samples}, 向量维度: {embedding_dim}")

# ==============================================================================
# Step 3: 构建倒排产品量化索引（IndexIVFPQ）
# ==============================================================================
# 参数配置：
nlist = 10  # 倒排簇数量
m = 8  # PQ 分割子空间数量 (768 可以被 8 整除，每组 96 维)
n_bits = 4  # 核心修复点：使用 4 比特 (2^4 = 16 个质心)，满足样本数 >= 16 的要求

quantizer = faiss.IndexFlatL2(embedding_dim)
index_ivfpq = faiss.IndexIVFPQ(quantizer, embedding_dim, nlist, m, n_bits)

# 训练与添加向量
print("\n正在训练并构建 IndexIVFPQ 索引...")
index_ivfpq.train(embeddings)
index_ivfpq.add(embeddings)
index_ivfpq.nprobe = 5  # 设置查询时探索的簇数量

print(f"IndexIVFPQ 构建成功！索引中的向量总数: {index_ivfpq.ntotal}")


# ==============================================================================
# Step 4: 定义检索与 Rerank 重排序函数
# ==============================================================================
def search_optimized_medical_documents(query, top_k=5):
    """阶段 1：使用 IVFPQ 索引进行高效粗召回"""
    query_embedding = (
        generate_embedding(query).reshape(1, -1).astype("float32")
    )

    # 在 FAISS 索引中检索
    distances, indices = index_ivfpq.search(query_embedding, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx != -1 and idx < len(cleaned_df):
            doc_row = cleaned_df.iloc[idx]
            result = {
                "id": doc_row["id"],
                "title": doc_row["title"],
                "abstract": doc_row["abstract"],
                "distance": float(dist),
                # 修复点：将原始向量存入字典，以便下游 Rerank 精确计算
                "embedding": doc_row["embedding"],
            }
            results.append(result)

    return results, query_embedding


def rerank_results(query_embedding, initial_results):
    """阶段 2：使用原始未压缩向量进行余弦相似度精细重排序"""
    reranked_results = []
    for result in initial_results:
        # 提取当前文档的高维原始向量
        doc_embedding = np.array(result["embedding"]).reshape(1, -1)

        # 计算精确的余弦相似度 (Cosine Similarity)
        similarity_score = float(
            cosine_similarity(query_embedding, doc_embedding)[0][0]
        )
        result["similarity_score"] = similarity_score
        reranked_results.append(result)

    # 根据余弦相似度从高到低重排
    reranked_results.sort(key=lambda x: x["similarity_score"], reverse=True)
    return reranked_results


# ==============================================================================
# Step 5: 执行完整检索测试
# ==============================================================================
query_text = "diabetes treatment advancements"
print(f"\n" + "=" * 50)
print(f"【用户查询文本】: '{query_text}'")
print("=" * 50)

# 1. IVFPQ 粗召回
initial_results, query_vec = search_optimized_medical_documents(
    query_text, top_k=5
)

# 2. 精细重排序 (Rerank)
final_results = rerank_results(query_vec, initial_results)

# 3. 输出检索结果
print("\n【重排序 (Rerank) 后的最终匹配结果】:")
for i, res in enumerate(final_results, 1):
    print(f"\nResult {i}:")
    print(f"  ├─ 文档 ID         : {res['id']}")
    print(f"  ├─ 标题            : {res['title']}")
    print(f"  ├─ 摘要 (前80字)   : {res['abstract'][:80]}...")
    print(f"  ├─ IVFPQ L2 距离   : {res['distance']:.4f}")
    print(f"  └─ Cosine 余弦分数 : {res['similarity_score']:.4f}")
