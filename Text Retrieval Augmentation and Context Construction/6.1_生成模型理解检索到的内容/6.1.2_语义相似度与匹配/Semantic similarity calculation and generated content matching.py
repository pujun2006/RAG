import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoTokenizer, pipeline

# 设置设备
device = "cuda" if torch.cuda.is_available() else "cpu"


# -------------------------------------------------------------
# Step 1: 修正后的中文嵌入生成函数（带 Padding 掩码处理）
# -------------------------------------------------------------
def generate_embeddings(texts, model_name="bert-base-chinese"):
    """使用中文 BERT 生成精准的文本嵌入向量"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)

    # 批处理编码，提高运行效率
    inputs = tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # 带有 attention_mask 的 Mean Pooling（剔除 Padding 补零的影响）
        mask = inputs["attention_mask"].unsqueeze(-1)
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask

    return embeddings.cpu().numpy()


# -------------------------------------------------------------
# Step 2 & 3: 准备数据并生成中文向量
# -------------------------------------------------------------
retrieved_texts = [
    "大语言模型的发展在生成任务中非常关键。",
    "语义相似度有助于提高检索与生成的相关性。",
    "嵌入技术帮助模型理解文本的语义。",
    "人工智能通过嵌入生成和向量化实现内容匹配。",
]

# 生成候选语料和查询的嵌入向量
retrieved_embeddings = generate_embeddings(retrieved_texts)

query = "如何使用语义相似度来提升生成内容的准确性？"
query_embedding = generate_embeddings([query])[0]

# -------------------------------------------------------------
# Step 4 & 5: 计算相似度并挑选 Top-N 上下文
# -------------------------------------------------------------
similarity_scores = cosine_similarity([query_embedding], retrieved_embeddings)[
    0
]
top_n = 2
top_indices = np.argsort(similarity_scores)[-top_n:][::-1]

# 拼接 Top-N 相关片段
contextual_text = "\n".join([retrieved_texts[i] for i in top_indices])
print("=== 检索筛选出的相关上下文 ===")
print(contextual_text)
print("=" * 35)

# -------------------------------------------------------------
# Step 6: 使用开源中文大模型生成回答
# -------------------------------------------------------------
# 替换为 HuggingFace 可用的开源生成模型 (例如 Qwen2.5-0.5B-Instruct)
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

generator = pipeline(
    "text-generation",
    model=gen_model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

# 构建标准的 RAG Prompt 格式
prompt = f"请根据参考信息回答问题。\n\n参考信息：\n{contextual_text}\n\n问题：{query}\n\n回答：\n"

# 使用 max_new_tokens 明确指定生成新文本的最大长度
result = generator(prompt, max_new_tokens=150, do_sample=False)

# 打印生成的回答
generated_output = result[0]["generated_text"][len(prompt) :]
print("\n=== 模型生成的回答 ===")
print(generated_output.strip())
