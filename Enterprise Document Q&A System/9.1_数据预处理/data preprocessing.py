import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

# 设置运行设备
device = "cuda" if torch.cuda.is_available() else "cpu"

# ==============================================================================
# Step 1: 创建示例数据集与数据清洗
# ==============================================================================
data = {
    "doc_id": [1, 2, 3],
    "text": [
        "Python是数据科学的基础工具。",
        "机器学习可以应用于多种场景，包括图像分类和自然自然语言处理。",
        "深度学习推动了计算机视觉的进步。",
    ],
}

df = pd.DataFrame(data)

# 数据清洗：去除多余空白、统一大小写
df["text"] = (
    df["text"].str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
)
print("【清洗后的数据】:\n", df)

# ==============================================================================
# Step 2: 加载中文预训练嵌入模型与分词器
# ==============================================================================
# 修正点 1：替换为中文专用的 embedding 模型
model_name = "BAAI/bge-small-zh-v1.5"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()


# 修正点 2：带 attention_mask 的标准 Mean Pooling 函数
def mean_pooling(model_output, attention_mask):
    """忽略 Padding Token 的精确均值池化"""
    token_embeddings = (
        model_output[0]  # First element of model_output contains all token embeddings
    )
    input_mask_expanded = (
        attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    )
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
        input_mask_expanded.sum(1), min=1e-9
    )


# 定义生成嵌入向量的函数
def generate_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512,
        padding=True,
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # 正确过滤掉 padding token 后计算特征均值
        sentence_embeddings = mean_pooling(outputs, inputs["attention_mask"])
        # 归一化 (方便后续直接用点积计算余弦相似度)
        sentence_embeddings = torch.nn.functional.normalize(
            sentence_embeddings, p=2, dim=1
        )

    return sentence_embeddings.cpu().squeeze().numpy()


# ==============================================================================
# Step 3: 生成嵌入向量与 NumPy 持久化存储
# ==============================================================================
df["embedding"] = df["text"].apply(generate_embedding)

print("\n【嵌入向量维度】:", df["embedding"].iloc[0].shape)
print("【嵌入向量预览】:\n", df[["doc_id", "embedding"]])

# 将嵌入向量拼接为 2D 矩阵并保存
embeddings = np.vstack(df["embedding"].values).astype("float32")
doc_ids = df["doc_id"].values

np.save("embeddings.npy", embeddings)
np.save("doc_ids.npy", doc_ids)

print("\n嵌入向量已成功存储到 'embeddings.npy'")
print("文档ID已成功存储到 'doc_ids.npy'")
