import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoTokenizer, pipeline

# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------------------------------------------
# Step 1: 修正嵌入生成函数（支持中文 + Padding 掩码处理）
# -------------------------------------------------------------
def generate_embeddings(texts, model_name="bert-base-chinese"):
    """使用中文 BERT 模型生成精准的文本嵌入向量"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    # 支持批处理输入
    inputs = tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # 带有 attention_mask 的 Mean Pooling
        mask = inputs["attention_mask"].unsqueeze(-1)
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask

    return embeddings.cpu().numpy()


# -------------------------------------------------------------
# Step 2: 准备检索数据并生成嵌入
# -------------------------------------------------------------
retrieved_texts = [
    "大模型的发展涉及多层神经网络的深度学习。",
    "生成式AI的核心是理解语言的复杂性和多样性。",
    "嵌入技术让模型能够从数据中提取有意义的特征。",
    "人工智能系统通过数据驱动生成有意义的内容。",
]

# 修正点：生成中文文本向量
retrieved_embeddings = generate_embeddings(retrieved_texts)

# -------------------------------------------------------------
# Step 3: 计算相似度并选择 Top-N 上下文
# -------------------------------------------------------------
query = "请解释大模型如何在内容生成中理解上下文。"
query_embedding = generate_embeddings([query])

# 计算余弦相似度
similarity_scores = cosine_similarity(query_embedding, retrieved_embeddings)[0]
top_n = 2
top_indices = np.argsort(similarity_scores)[-top_n:][::-1]

contextual_text = "\n".join([retrieved_texts[i] for i in top_indices])
print("=== 检索获得的最佳上下文 ===")
print(contextual_text)
print("=" * 30)

# -------------------------------------------------------------
# Step 4: 使用开源生成模型进行 RAG 问答
# -------------------------------------------------------------
# 修正点：替换为 HuggingFace 可用的开源中文大模型（例如 Qwen2.5-0.5B）
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

generator = pipeline(
    "text-generation",
    model=gen_model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

# 构建符合对话模型的标准 Prompt
prompt = f"请根据以下参考信息回答问题。\n\n【参考信息】：\n{contextual_text}\n\n【问题】：{query}\n\n【回答】：\n"

# 生成回答（使用 max_new_tokens 控制新生成的文本长度）
result = generator(prompt, max_new_tokens=150, do_sample=False)

print("\n=== 生成的模型回答 ===")
# 打印剔除 Prompt 后的生成内容
output_text = result[0]["generated_text"][len(prompt) :]
print(output_text.strip())
