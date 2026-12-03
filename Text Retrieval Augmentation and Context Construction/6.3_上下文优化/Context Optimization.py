import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoTokenizer, pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"

embed_model_name = "bert-base-chinese"
embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name).to(device)
embed_model.eval()


def generate_embeddings(texts):
    inputs = embed_tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)
    with torch.no_grad():
        outputs = embed_model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask
    return embeddings.cpu().numpy()


def mmr_optimize_context(
    query_emb, doc_embs, doc_texts, top_k=3, lambda_param=0.7, min_score=0.0
):
    """结合相关性与多样性（MMR）筛选上下文，减少语义冗余"""
    query_sims = cosine_similarity([query_emb], doc_embs)[0]
    candidate_indices = [
        i for i, score in enumerate(query_sims) if score >= min_score
    ]

    selected_indices = []
    while candidate_indices and len(selected_indices) < top_k:
        best_idx = None
        best_mmr_score = -np.inf

        for idx in candidate_indices:
            relevance = query_sims[idx]
            if not selected_indices:
                redundancy = 0.0
            else:
                # 计算当前候选与已选上下文的最大相似度，作为冗余惩罚项
                sim_to_selected = cosine_similarity(
                    [doc_embs[idx]], doc_embs[selected_indices]
                )[0]
                redundancy = float(np.max(sim_to_selected))

            mmr_score = lambda_param * relevance - (1 - lambda_param) * redundancy
            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_idx = idx

        selected_indices.append(best_idx)
        candidate_indices.remove(best_idx)

    return [doc_texts[i] for i in selected_indices]


retrieved_texts = [
    "生成模型在上下文构建中需要精简冗余信息。",
    "冗余内容的去除可以有效提升生成内容的准确性。",
    "上下文构建需聚焦在最相关的信息上。",
    "在多轮对话中，冗余信息往往影响生成效果。",
    "优先考虑相关内容，减少不必要的信息干扰。",
]

retrieved_embeddings = generate_embeddings(retrieved_texts)
query = "如何在生成内容中减少上下文冗余信息？"
query_embedding = generate_embeddings([query])[0]

# 使用 MMR 进行相关性 + 去冗余优化（lambda_param 越大越偏重相关性，越小越偏重去重）
optimized_texts = mmr_optimize_context(
    query_embedding,
    retrieved_embeddings,
    retrieved_texts,
    top_k=3,
    lambda_param=0.65,
    min_score=0.5,
)

contextual_text = "\n".join(f"- {t}" for t in optimized_texts)
print("=== MMR 优化后的上下文内容 ===")
print(contextual_text)
print("=" * 35)

gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
generator = pipeline(
    "text-generation",
    model=gen_model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

formatted_input = f"请根据以下参考信息回答问题。\n\n参考信息：\n{contextual_text}\n\n问题：{query}\n\n回答：\n"
result = generator(formatted_input, max_new_tokens=150, do_sample=False)
output_text = result[0]["generated_text"][len(formatted_input) :]

print("\n=== 生成的模型回答 ===")
print(output_text.strip())
