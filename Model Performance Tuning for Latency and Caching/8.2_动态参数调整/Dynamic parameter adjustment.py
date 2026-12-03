from dataclasses import dataclass
from typing import Dict, List, Tuple
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# Step 0: 运行设备与基础模型初始化
# ==============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

data: List[str] = [
    "Python编程是数据科学的基础，常用于数据清洗、统计分析和建模。",
    "机器学习可以用于图像分类、推荐系统和自然语言处理任务。",
    "深度学习在计算机视觉与语音识别中取得了显著进展。",
    "生成式AI可用于自动生成文本、代码辅助和跨语言翻译。",
    "向量检索结合语义嵌入能够提升信息检索的召回与准确率。",
]

embed_model_name = "BAAI/bge-small-zh-v1.5"
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

model_embed = SentenceTransformer(embed_model_name, device=device)
embeddings_matrix = model_embed.encode(
    data, normalize_embeddings=True
).astype("float32")

dimension = embeddings_matrix.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings_matrix)

tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
model_generate = AutoModelForCausalLM.from_pretrained(
    gen_model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model_generate.eval()


# ==============================================================================
# Step 1: 动态参数策略配置与联合计算
# ==============================================================================
@dataclass
class DynamicRAGConfig:
    # 查询长度分档阈值与初筛参数
    long_query_threshold: int = 20
    short_top_k: int = 1
    long_top_k: int = 3
    max_top_k: int = 4

    # 检索置信度阈值（余弦相似度，范围 [-1, 1]）
    score_threshold: float = 0.45       # 低于该阈值视为无可靠参考资料
    high_conf_threshold: float = 0.65   # 高置信度分界线
    retry_margin: float = 0.12          # 边缘分数 [threshold - margin, threshold) 扩大召回

    # 生成预算与温度参数
    short_max_tokens: int = 64
    long_max_tokens: int = 128
    high_conf_temp: float = 0.5
    mid_conf_temp: float = 0.15
    top_p: float = 0.85


def plan_retrieval_and_generation(
    query: str,
    scores: np.ndarray,
    indices: np.ndarray,
    cfg: DynamicRAGConfig,
) -> Tuple[List[Tuple[float, str]], float, int, str, bool]:
    """
    结合查询长度与检索得分，协同确定：
    (有效上下文[(score, text), ...], temperature, max_new_tokens, system_prompt, abstained)
    """
    is_long_query = len(query) > cfg.long_query_threshold
    max_tokens = cfg.long_max_tokens if is_long_query else cfg.short_max_tokens

    valid_items: List[Tuple[float, str]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and 0 <= idx < len(data) and float(score) >= cfg.score_threshold:
            valid_items.append((float(score), data[int(idx)]))

    # 无任何文档达到最低阈值：直接拒答，避免编造与无效生成
    if not valid_items:
        return [], 0.0, max_tokens, "", True

    top_score = valid_items[0][0]

    # 高置信度：允许适度归纳表达；中低置信度：压低 temperature 并强制严格依原文
    if top_score >= cfg.high_conf_threshold:
        temperature = cfg.high_conf_temp
        system_prompt = (
            "你是一个严谨的中文问答助手。请依据提供的参考资料清晰回答问题，"
            "可做适度归纳整合，但严禁引入参考资料之外的事实。"
        )
    else:
        temperature = cfg.mid_conf_temp
        system_prompt = (
            "你是一个极其严谨的中文问答助手。当前参考资料与问题匹配度一般，"
            "请严格仅使用参考资料中的信息作答；若资料不足以回答，请明确说明资料不足，切勿猜测。"
        )

    return valid_items, temperature, max_tokens, system_prompt, False


# ==============================================================================
# Step 2: 安全的动态检索与对话模板生成
# ==============================================================================
def generate_answer(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_new_tokens: int,
    top_p: float,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    formatted_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)

    do_sample = temperature > 0.0
    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        outputs = model_generate.generate(**inputs, **gen_kwargs)

    input_len = inputs.input_ids.shape[1]
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


def retrieve_and_generate_dynamic(
    query: str, cfg: DynamicRAGConfig, verbose: bool = True
) -> Dict[str, object]:
    if len(data) == 0 or index.ntotal == 0:
        return {
            "query": query,
            "answer": "知识库为空，无法回答。",
            "contexts": [],
            "top_score": 0.0,
            "temperature": 0.0,
            "max_new_tokens": 0,
            "abstained": True,
        }

    query_embedding = model_embed.encode(
        [query], normalize_embeddings=True
    ).astype("float32")

    # 1. 按查询长度决定首轮召回深度，并做安全上限拦截
    initial_k = cfg.long_top_k if len(query) > cfg.long_query_threshold else cfg.short_top_k
    initial_k = min(initial_k, len(data), index.ntotal)
    scores, indices = index.search(query_embedding, initial_k)

    # 2. 边缘相似度兜底：若最高分略低于阈值但处于 [threshold - retry_margin, threshold)，扩大召回再判
    top_score_raw = float(scores[0][0]) if len(scores[0]) > 0 else -1.0
    expanded_k = min(cfg.max_top_k, len(data), index.ntotal)
    if (
        (cfg.score_threshold - cfg.retry_margin) <= top_score_raw < cfg.score_threshold
        and expanded_k > initial_k
    ):
        scores, indices = index.search(query_embedding, expanded_k)

    # 3. 协同计算生成参数与上下文
    valid_items, temperature, max_tokens, system_prompt, abstained = (
        plan_retrieval_and_generation(query, scores, indices, cfg)
    )

    if abstained:
        answer = "根据当前参考资料，暂无足够可靠的信息回答该问题。"
        if verbose:
            print(
                f"\n【动态调节结果】(查询长度: {len(query)}, 最高相似度: {top_score_raw:.4f}) -> "
                f"触发拒答 (阈值={cfg.score_threshold})"
            )
        return {
            "query": query,
            "answer": answer,
            "contexts": [],
            "top_score": top_score_raw,
            "temperature": temperature,
            "max_new_tokens": max_tokens,
            "abstained": True,
        }

    # 按查询长度控制最终保留条数，避免短查询塞入过多上下文
    max_keep = cfg.long_top_k if len(query) > cfg.long_query_threshold else cfg.short_top_k
    kept_items = valid_items[:max_keep]
    contexts = [text for _, text in kept_items]

    if verbose:
        print(
            f"\n【动态调节参数】(长度={len(query)}, top_score={kept_items[0][0]:.4f}) -> "
            f"{{'kept_k': {len(contexts)}, 'temperature': {temperature}, 'max_new_tokens': {max_tokens}}}"
        )
        print("【有效参考资料】:\n" + "\n".join(f"- {c} (score={s:.4f})" for s, c in kept_items))

    user_prompt = (
        "参考资料：\n"
        + "\n".join(f"- {c}" for c in contexts)
        + f"\n\n问题：{query}"
    )

    answer = generate_answer(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_new_tokens=max_tokens,
        top_p=cfg.top_p,
    )

    return {
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "top_score": kept_items[0][0],
        "temperature": temperature,
        "max_new_tokens": max_tokens,
        "abstained": False,
    }


# ==============================================================================
# Step 3: 简单对比评测（验证动态策略是否优于固定参数）
# ==============================================================================
eval_cases = [
    {"query": "Python数据科学", "should_answer": True, "keywords": ["Python", "数据科学"]},
    {
        "query": "请问如何使用生成式AI以及机器学习技术来改进现在的自然语言处理应用？",
        "should_answer": True,
        "keywords": ["生成式AI", "机器学习"],
    },
    {"query": "量子计算如何破解RSA加密？", "should_answer": False, "keywords": []},
]


def evaluate_dynamic_cfg(cfg: DynamicRAGConfig) -> float:
    total_score = 0.0
    for case in eval_cases:
        res = retrieve_and_generate_dynamic(case["query"], cfg, verbose=False)
        abstained = bool(res["abstained"])
        answer = str(res["answer"])

        if case["should_answer"]:
            if abstained:
                total_score += 0.0
            else:
                kw_hits = sum(1 for kw in case["keywords"] if kw in answer)
                total_score += kw_hits / max(len(case["keywords"]), 1)
        else:
            total_score += 1.0 if abstained else 0.0

    return total_score / len(eval_cases)


# ==============================================================================
# Step 4: 运行测试
# ==============================================================================
if __name__ == "__main__":
    default_cfg = DynamicRAGConfig()

    print("=" * 50)
    print(">>> 测试短查询 <<<")
    res_short = retrieve_and_generate_dynamic("Python数据科学", default_cfg)
    print("\n[AI 响应]:\n", res_short["answer"])

    print("\n" + "=" * 50)
    print(">>> 测试长查询 <<<")
    res_long = retrieve_and_generate_dynamic(
        "请问如何使用生成式AI以及机器学习技术来改进现在的自然语言处理应用？",
        default_cfg,
    )
    print("\n[AI 响应]:\n", res_long["answer"])

    print("\n" + "=" * 50)
    print(">>> 测试库外问题（拒答验证） <<<")
    res_ood = retrieve_and_generate_dynamic("量子计算如何破解RSA加密？", default_cfg)
    print("\n[AI 响应]:\n", res_ood["answer"])

    # 对比两组不同阈值的动态配置得分
    strict_cfg = DynamicRAGConfig(score_threshold=0.52, high_conf_threshold=0.68)
    print("\n" + "=" * 50)
    print(f"默认动态配置综合得分: {evaluate_dynamic_cfg(default_cfg):.3f}")
    print(f"更严阈值配置综合得分: {evaluate_dynamic_cfg(strict_cfg):.3f}")
