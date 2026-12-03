import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, pipeline

# 1. 设备与模型缓存（避免重复加载权重）
device = "cuda" if torch.cuda.is_available() else "cpu"
embed_model_name = "bert-base-chinese"  # 实际生产建议替换为专用检索模型，如 BAAI/bge-small-zh-v1.5
rerank_model_name = "BAAI/bge-reranker-base"  # 可选精排模型；若离线环境不可用会自动降级为相似度排序
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name).to(device)
embed_model.eval()


def generate_embeddings(texts, normalize=True):
    """使用编码模型生成句向量（带 Attention Mask 的 Mean Pooling + 可选 L2 归一化）"""
    if not texts:
        return np.array([])

    inputs = embed_tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)

    with torch.no_grad():
        outputs = embed_model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask

        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    return embeddings.cpu().numpy()


def try_load_reranker(model_name):
    """尝试加载 Cross-Encoder 重排模型；不可用时返回 None 以安全回退"""
    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        mdl.eval()
        return tok, mdl
    except Exception:
        return None


reranker_bundle = try_load_reranker(rerank_model_name)


def rerank_candidates(query_text, candidates_with_scores, top_k=2, min_sim_threshold=0.0):
    """
    先做基础阈值过滤，再使用 Cross-Encoder 精排（若可用），最后按相关度从高到低返回 Top-K。
    candidates_with_scores: [(text, sim_score), ...]
    """
    filtered = [(t, s) for t, s in candidates_with_scores if s >= min_sim_threshold]
    if not filtered:
        filtered = candidates_with_scores

    if reranker_bundle is not None:
        r_tok, r_mdl = reranker_bundle
        pairs = [[query_text, t] for t, _ in filtered]
        inputs = r_tok(
            pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            logits = r_mdl(**inputs).logits.view(-1).cpu().numpy()
        ranked = sorted(
            zip([t for t, _ in filtered], logits),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked[:top_k]

    # 回退方案：按向量余弦相似度降序排列
    ranked = sorted(filtered, key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


def build_context_with_history(history, ranked_chunks):
    """
    整合多轮对话历史与精排后的参考证据，控制信息噪声。
    history: [{"role": "user" | "assistant", "content": "..."}, ...]
    ranked_chunks: [(chunk_text, score), ...]
    """
    history_lines = []
    for turn in history[-4:]:  # 仅保留最近几轮，避免历史过长挤占有效上下文
        role_cn = "用户" if turn["role"] == "user" else "助手"
        history_lines.append(f"{role_cn}：{turn['content']}")
    history_text = "\n".join(history_lines) if history_lines else "无"

    evidence_lines = [
        f"[证据 {idx + 1} | 相关度 {score:.4f}] {text}"
        for idx, (text, score) in enumerate(ranked_chunks)
    ]
    evidence_text = "\n".join(evidence_lines) if evidence_lines else "无可用参考信息"

    return history_text, evidence_text


# 2. 准备知识库语料与多轮对话示例
retrieved_texts = [
    "生成模型通常基于大量数据训练，依赖模式匹配生成内容。",
    "检索增强生成结合了语义匹配和内容生成的优势。",
    "在复杂任务中，嵌入模型帮助生成模型获取更丰富的上下文信息。",
    "多轮对话的实现需要考虑上下文和逻辑的一致性。",
]

chat_history = [
    {"role": "user", "content": "我们在做中文对话系统，经常遇到上下文理解偏掉的情况。"},
    {"role": "assistant", "content": "这通常与历史状态维护、相关背景检索以及指令约束有关。"},
]

query = "如何在多轮对话中增强生成模型的理解能力？"

# 3. 向量检索初筛
retrieved_embeddings = generate_embeddings(retrieved_texts, normalize=True)
query_embedding = generate_embeddings([query], normalize=True)[0]

similarity_scores = cosine_similarity([query_embedding], retrieved_embeddings)[0]
candidates_with_scores = list(zip(retrieved_texts, similarity_scores))

# 4. 精排筛选 Top-K
top_ranked = rerank_candidates(
    query_text=query,
    candidates_with_scores=candidates_with_scores,
    top_k=2,
    min_sim_threshold=0.0,
)

history_text, evidence_text = build_context_with_history(chat_history, top_ranked)

print("=== 多轮对话历史 ===")
print(history_text)
print("\n=== 精排后的参考证据 ===")
print(evidence_text)
print("=" * 40)

# 5. 使用 Instruct 模型的 Chat Template 生成回答
gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
generator = pipeline(
    "text-generation",
    model=gen_model_name,
    tokenizer=gen_tokenizer,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

system_prompt = (
    "你是一个严谨的中文技术助手。"
    "请优先结合提供的【历史对话】与【参考证据】回答【当前问题】；"
    "若参考证据不足以支撑某项结论，请明确说明不确定或未提及，不要臆测编造。"
)

user_prompt = (
    f"【历史对话】\n{history_text}\n\n"
    f"【参考证据】\n{evidence_text}\n\n"
    f"【当前问题】\n{query}\n\n"
    "请给出条理清晰、紧扣上下文的回答："
)

messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_prompt},
]

rendered_prompt = gen_tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

result = generator(
    rendered_prompt,
    max_new_tokens=200,
    do_sample=False,
    pad_token_id=gen_tokenizer.eos_token_id,
)

generated_output = result[0]["generated_text"][len(rendered_prompt) :]
print("\n=== 模型生成的回答 ===")
print(generated_output.strip())
