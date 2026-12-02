import numpy as np
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import pandas as pd

import matplotlib
matplotlib.use('TkAgg')  # 强制指定使用系统的 Tk 窗口渲染后端
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Step 1: 构造示例数据集
# 假设有5个文本样本，每个文本经过嵌入生成3维向量
# 在实际应用中，向量可以更高维度，此处简化为3维向量便于理解
data_vectors = np.array([[0.5, 0.2, 0.1],
                         [0.4, 0.3, 0.9],
                         [0.6, 0.1, 0.7],
                         [0.9, 0.6, 0.2],
                         [0.2, 0.5, 0.3]])

# 创建一个数据框存储向量及其对应的文本ID
df = pd.DataFrame(data_vectors, columns=["dim1", "dim2", "dim3"])
df['text_id'] = ["text1", "text2", "text3", "text4", "text5"]

print("数据集向量表示：\n", df)


# Step 2: 定义相似性度量函数
# Euclidean Distance计算函数
def euclidean_similarity(query_vector, data_vectors):
    """
    计算查询向量与数据集中向量的欧氏距离
    """
    return euclidean_distances([query_vector], data_vectors)[0]


# Cosine Similarity计算函数
def cosine_similarity_score(query_vector, data_vectors):
    """
    计算查询向量与数据集中向量的余弦相似度
    """
    return cosine_similarity([query_vector], data_vectors)[0]


# Step 3: 构建基础检索函数
def search_by_similarity(query_vector, data_vectors,
                         metric='euclidean', top_k=3):
    """
    根据相似性度量方法对查询向量进行检索
   -metric: 'euclidean'或'cosine'，选择相似性度量方法
   -top_k: 返回前k个相似数据点
    """
    if metric == 'euclidean':
        distances = euclidean_similarity(query_vector, data_vectors)
        # 欧氏距离越小越相似，升序排序
        sorted_indices = np.argsort(distances)[:top_k]
    elif metric == 'cosine':
        scores = cosine_similarity_score(query_vector, data_vectors)
        # 余弦相似度越大越相似，降序排序
        sorted_indices = np.argsort(-scores)[:top_k]
    else:
        raise ValueError("不支持的度量方法。请选择 'euclidean' 或 'cosine'")

    # 返回最相似的top_k个向量及其对应的相似度/距离值
    results = []
    for idx in sorted_indices:
        if metric == 'euclidean':
            results.append((df.iloc[idx]['text_id'], distances[idx]))
        else:
            results.append((df.iloc[idx]['text_id'], scores[idx]))
    return results


# Step 4: 进行示例检索
# 设置查询向量，用于计算与数据集中向量的相似性
query_vector = np.array([0.45, 0.25, 0.15])

# 欧氏距离检索
print("\n使用欧氏距离检索结果：")
euclidean_results = search_by_similarity(query_vector,
                                         data_vectors, metric='euclidean')
for text_id, distance in euclidean_results:
    print(f"文本ID: {text_id}, 距离: {distance:.4f}")

# 余弦相似度检索
print("\n使用余弦相似度检索结果：")
cosine_results = search_by_similarity(query_vector,
                                      data_vectors, metric='cosine')
for text_id, score in cosine_results:
    print(f"文本ID: {text_id}, 相似度: {score:.4f}")

# Step 5: 将查询结果可视化
# 使用Matplotlib展示向量的分布和查询点的位置
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

# 绘制数据集中的样本向量
ax.scatter(data_vectors[:, 0], data_vectors[:, 1],
           data_vectors[:, 2], color='blue', label='Data Vectors')
# 绘制查询向量
ax.scatter(query_vector[0], query_vector[1], query_vector[2],
           color='red', s=100, label='Query Vector')

# 标注文本ID
for i, text_id in enumerate(df['text_id']):
    ax.text(data_vectors[i, 0], data_vectors[i, 1],
            data_vectors[i, 2], text_id)

# 设置图形属性
ax.set_xlabel('Dimension 1')
ax.set_ylabel('Dimension 2')
ax.set_zlabel('Dimension 3')
plt.title("向量空间中的数据点和查询向量")
plt.legend()
plt.show()
