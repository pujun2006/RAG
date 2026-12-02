import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------------------------------------------
# Step 1: 修正后的嵌入生成函数
# -------------------------------------------------------------
def generate_embeddings(texts, model_name="bert-base-chinese"):
    """生成文本的嵌入向量（支持中文与 Batch 批处理）"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    # 批处理编码，无需循环遍历
    inputs = tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

        # 结合 attention_mask 进行正确的 Mean Pooling（剔除 Padding Token）
        mask = inputs["attention_mask"].unsqueeze(-1)
        token_embeddings = outputs.last_hidden_state
        sum_embeddings = torch.sum(token_embeddings * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask

    return mean_pooled.cpu().numpy()


# -------------------------------------------------------------
# Step 2: 生成嵌入并保存至本地 .npy 文件
# -------------------------------------------------------------
texts = [
    "如何管理糖尿病的饮食？",
    "什么是健康的饮食习惯？",
    "糖尿病患者应避免高糖食物",
    "糖尿病与饮食的关系",
]

# 修正点：改用中文 BERT 模型
embeddings = generate_embeddings(texts, model_name="bert-base-chinese")

# 保存向量数组为 .npy 文件
np.save("text_embeddings.npy", embeddings)
print(f"嵌入已保存至 'text_embeddings.npy' 文件，形状为: {embeddings.shape}")

# -------------------------------------------------------------
# Step 3: 从 .npy 文件读取并验证
# -------------------------------------------------------------
loaded_embeddings = np.load("text_embeddings.npy")
print(f"\n已成功加载嵌入，数组形状: {loaded_embeddings.shape}")
print("前两条向量的前 5 个维度示例：")
print(loaded_embeddings[:2, :5])
