import numpy as np
from sklearn.metrics.pairwise import euclidean_distances,\
cosine_similarity

# 示例数据
data_vectors=np.array([[0.1, 0.2, 0.3],
                            [0.4, 0.5, 0.6],
                            [0.7, 0.6, 0.9],
                            [0.2, 0.3, 0.4],
                            [0.9, 0.6, 0.1]])

# 查询向量
query_vector=np.array([0.15, 0.25, 0.35])

# 线性搜索函数
def linear_search(query_vector, data_vectors, metric='euclidean', top_k=3):
    if metric=='euclidean':
        distances=euclidean_distances([query_vector], data_vectors)[0]
        sorted_indices=np.argsort(distances)[:top_k]
        results=[(idx, distances[idx]) for idx in sorted_indices]
    elif metric=='cosine':
        scores=cosine_similarity([query_vector], data_vectors)[0]
        sorted_indices=np.argsort(-scores)[:top_k]
        results=[(idx, scores[idx]) for idx in sorted_indices]
    else:
        raise ValueError("不支持的度量方法。选择 'euclidean' 或 'cosine'")
    return results

# 运行线性搜索
print("线性搜索-欧氏距离结果：")
euclidean_results=linear_search(query_vector,
                   data_vectors, metric='euclidean')
for idx, distance in euclidean_results:
    print(f"向量索引: {idx}, 距离: {distance:.4f}")

print("\n线性搜索-余弦相似度结果：")
cosine_results=linear_search(query_vector, data_vectors, metric='cosine')
for idx, score in cosine_results:
    print(f"向量索引: {idx}, 相似度: {score:.4f}")
