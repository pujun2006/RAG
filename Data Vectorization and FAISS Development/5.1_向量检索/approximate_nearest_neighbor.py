import faiss
import numpy as np

# 1. 构造示例数据
data_vectors = np.random.rand(10000, 126).astype('float32')
query_vector = np.random.rand(1, 126).astype('float32')

dimension = 126
nlist = 100

# 2. 创建粗量化器 (Quantizer)
quantizer = faiss.IndexFlatL2(dimension)

# 3. 修正点：按位置参数传入 quantizer, dimension, nlist
index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

# 4. 训练与添加向量
index.train(data_vectors)
index.add(data_vectors)
print(f"FAISS索引已创建并添加向量，总数：{index.ntotal}")

# 5. 执行检索
k = 5
index.nprobe = 10
distances, indices = index.search(query_vector, k)

print("FAISS近似最近邻检索结果：")
for i in range(k):
    print(f"向量索引: {indices[0][i]}, 距离: {distances[0][i]:.4f}")
