# 导入必要的库
from sentence_transformers import SentenceTransformer
import faiss

# 初始化Sentence-BERT模型
model_name="sentence-transformers/all-MiniLM-L6-v2"
model=SentenceTransformer(model_name)

# 文本数据集（假设有大量文档）
documents=[
    "Artificial intelligence is used to simulate human intelligence in machines.",
    "Deep learning involves layers of neural networks.",
    "Natural language processing helps computers interpret and generate human language.",
    "Machine learning allows systems to improve with experience.",
    "Data science focuses on extracting knowledge from data.",
    # 假设还包含许多其他文档
]

# 使用Sentence-BERT生成嵌入
doc_embeddings=model.encode(documents)

# 创建FAISS索引并添加文档嵌入
dimension=doc_embeddings.shape[1]
index=faiss.IndexFlatL2(dimension)  # 创建L2距离索引
index.add(doc_embeddings)  # 添加文档向量

# 定义检索函数
def search_faiss(query_text, top_k=3):
    query_embedding=model.encode([query_text])  # 生成查询的嵌入
    distances, indices=index.search(query_embedding, top_k) # 搜索最相似的向量
    results=[(documents[i], distances[0][j]) for j,
                  i in enumerate(indices[0])]
    return results

# 测试查询
query_text="How does artificial intelligence work?"
results=search_faiss(query_text)

print("查询文本:", query_text)
print("\n检索到的相关文本:")
for result, distance in results:
    print(f"文本: {result}, 距离: {distance:.4f}")
