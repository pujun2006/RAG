import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# 1. 更换为支持中文的高性能向量模型（推荐 BGE 系列中文模型）
model_name = "BAAI/bge-small-zh-v1.5"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# 文档数据集
documents = [
    "人工智能是一种模仿人类智能的技术。",
    "深度学习是一种基于神经网络的机器学习方法。",
    "自然语言处理使得计算机能够理解和生成文本。",
    "机器学习让计算机通过数据自动进行学习。",
    "数据科学帮助分析复杂数据以提取信息。",
]


# 2. 改进的向量提取函数（带 Attention Mask + L2 归一化）
def embed_texts(texts):
    inputs = tokenizer(
        texts, padding=True, truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        outputs = model(**inputs)

    # 结合 attention_mask 进行精确 Mean Pooling
    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"].unsqueeze(-1)
    sum_embeddings = torch.sum(token_embeddings * attention_mask, dim=1)
    sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
    embeddings = sum_embeddings / sum_mask

    # 向量归一化 (L2 Normalization)
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    return embeddings.cpu().numpy()


# 获取文档向量嵌入并构建 FAISS 索引
doc_embeddings = embed_texts(documents)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)


# 查询函数
def search(query, top_k=2):
    query_embedding = embed_texts([query])
    distances, indices = index.search(query_embedding, top_k)
    return [(documents[i], distances[0][j]) for j, i in enumerate(indices[0])]


# 测试查询
query_text = "计算机如何理解文本？"
results = search(query_text)

print("查询:", query_text)
print("-" * 50)
for result, distance in results:
    print(f"文档: {result} (距离: {distance:.4f})")
