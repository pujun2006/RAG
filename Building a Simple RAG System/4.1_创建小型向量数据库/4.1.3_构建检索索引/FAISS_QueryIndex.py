# 导入必要的库
import pandas as pd
import numpy as np
import faiss
import pickle

# Step 1: 加载嵌入数据
# 假设嵌入数据保存在text_embeddings.pkl文件中（从5.1.2节生成）
with open("text_embeddings.pkl", "rb") as f:
    embeddings=pickle.load(f)

# 确认嵌入的数量和维度，以确保数据正确
embedding_dim=len(embeddings[0])
print(f"嵌入向量维度: {embedding_dim}, 嵌入数量: {len(embeddings)}")

# Step 2: 创建FAISS索引
# 选择IndexFlatL2作为索引类型，这是一种基于L2距离的平面索引
# 对于大型数据集，可以改用IndexIVFFlat进行分层索引来提升查询速度
index=faiss.IndexFlatL2(embedding_dim)  # 使用L2距离进行向量检索
print("FAISS索引已创建：IndexFlatL2")

# Step 3: 将嵌入数据添加到索引中
# FAISS接受numpy数组格式的数据，因此需要转换列表为numpy数组
embedding_matrix=np.array(embeddings).astype('float32')  # FAISS要求数据为float32类型
index.add(embedding_matrix)  # 将嵌入向量添加至索引
print(f"FAISS索引中添加了 {index.ntotal} 个向量")

# Step 4: 实现检索查询功能
# 定义查询函数，输入一个查询向量，返回最相似的n个结果
def search_faiss(query_vector, top_k=3):
    """
    使用FAISS索引进行查询，返回top_k个最相似的向量
    """
    # FAISS需要查询向量为numpy格式
    query_vector=np.array([query_vector]).astype('float32')
    distances, indices=index.search(query_vector, top_k)  # 查询最相似的top_k个结果
    return distances, indices

# Step 5: 测试查询功能
# 模拟一个查询向量（例如使用已有的嵌入向量之一来进行相似性检索）
query_vector=embedding_matrix[0]  # 使用第一个嵌入作为查询

# 查询最相似的3个向量
distances, indices=search_faiss(query_vector, top_k=3)

# 显示查询结果
print("\n查询结果：")
for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
    print(f"Rank {rank}: 文档ID={idx}, 距离={dist:.4f}")

# Step 6: 将索引存储到磁盘
# FAISS索引可以保存到文件，以便在重新启动时无需重新构建索引
faiss.write_index(index, "faiss_index_file.index")
print("\nFAISS索引已成功保存至 faiss_index_file.index")

# Step 7: 读取存储的FAISS索引
# 测试读取已保存的索引，以确保数据一致
index=faiss.read_index("faiss_index_file.index")
print("\nFAISS索引已从磁盘成功读取")

# 再次测试查询以确认索引的一致性
distances, indices=search_faiss(query_vector, top_k=3)
print("\n从读取的索引中再次查询结果：")
for rank, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
    print(f"Rank {rank}: 文档ID={idx}, 距离={dist:.4f}")
