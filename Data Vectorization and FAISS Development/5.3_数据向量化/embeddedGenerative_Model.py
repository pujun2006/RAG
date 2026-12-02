import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoTokenizer

# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------------------------------------------
# Step 1: 原生 Transformer 方式（使用【中文】BERT 模型）
# -------------------------------------------------------------
def generate_embeddings_hf(texts, model_name="bert-base-chinese"):
    """使用 HuggingFace 原生接口生成中文嵌入向量"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    # 支持 Batch 批处理，无需逐句 loop
    inputs = tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # 加上 attention_mask 保持准确的 mean pooling（忽略 padding 部分）
        mask = inputs["attention_mask"].unsqueeze(-1)
        token_embeddings = outputs.last_hidden_state
        sum_embeddings = torch.sum(token_embeddings * mask, 1)
        sum_mask = torch.clamp(mask.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask

    return mean_pooled.cpu().numpy()


# -------------------------------------------------------------
# Step 2: 准备中文示例文本数据
# -------------------------------------------------------------
texts = [
    "如何管理糖尿病的饮食？",
    "什么是健康的饮食习惯？",
    "糖尿病患者应避免高糖食物",
    "糖尿病与饮食的关系",
]

# 1. 使用中文 BERT 生成嵌入
bert_embeddings = generate_embeddings_hf(texts, model_name="bert-base-chinese")
bert_similarity = cosine_similarity(bert_embeddings)

print("--- 1. bert-base-chinese 相似度矩阵 ---")
print(np.round(bert_similarity, 4))


# -------------------------------------------------------------
# Step 3: 使用【多语言/中文专用的 SBERT】库处理（工业级标准写法）
# -------------------------------------------------------------
# 使用支持中文的多语言 Sentence-Transformer 模型
sbert_model_name = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
sbert_model = SentenceTransformer(sbert_model_name, device=device)

# SentenceTransformer 原生支持批处理编码
sbert_embeddings = sbert_model.encode(
    texts, normalize_embeddings=True
)  # 归一化后点积即等于余弦相似度

sbert_similarity = cosine_similarity(sbert_embeddings)

print("\n--- 2. Sentence-Transformers 多语言模型 相似度矩阵 ---")
print(np.round(sbert_similarity, 4))
