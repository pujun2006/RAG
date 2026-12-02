import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# 1. 更换为支持中文的高性能向量模型（推荐 BGE 系列中文模型）
model_name = "BAAI/bge-small-zh-v1.5"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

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

documents=[
    {"text": "人工智能是一种模仿人类智能的技术。", "category": "技术"},
    {"text": "深度学习是一种基于神经网络的机器学习方法。", "category": "技术"},
    {"text": "自然语言处理使得计算机能够理解和生成文本。", "category": "自然语言处理"},
    {"text": "机器学习让计算机通过数据自动进行学习。", "category": "机器学习"},
    {"text": "数据科学帮助分析复杂数据以提取信息。", "category": "数据科学"}
]

# 更新向量嵌入的创建函数
doc_texts=[doc["text"] for doc in documents]  # 提取文本数据
doc_embeddings=embed_texts(doc_texts)
dimension = doc_embeddings.shape[1]
index=faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

# 带过滤条件的检索函数
def search_with_filter(query, category=None, top_k=2):
    query_embedding=embed_texts([query])
    distances, indices=index.search(query_embedding, top_k * 2)  # 检索更多结果以便过滤

    # 筛选结果：只返回符合条件的文档
    filtered_results=[]
    for idx in indices[0]:
        doc=documents[idx]
        if category is None or doc["category"]==category:
            filtered_results.append((doc["text"], doc["category"]))
        if len(filtered_results)==top_k:
            break
    return filtered_results

# 测试带过滤条件的查询
query_text="如何通过数据分析信息？"
results=search_with_filter(query_text, category="数据科学")
print("查询结果：")
for text, category in results:
    print(f"文档: {text}, 类别: {category}")
