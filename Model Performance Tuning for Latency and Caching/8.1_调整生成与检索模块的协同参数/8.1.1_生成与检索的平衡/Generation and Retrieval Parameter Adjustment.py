from dataclasses import dataclass
from typing import Dict, List, Tuple
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==============================================================================
# 0. 运行设备与基础模型初始化
# ==============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

knowledge_base: List[str] = [
    "Python编程是数据科学的基础，常用于数据清洗、统计分析和建模。",
    "机器学习可以用于图像分类、推荐系统和自然语言处理任务。",
    "深度学习在计算机视觉与语音识别中取得了显著进展。",
    "生成式AI可用于自动生成文本、代码辅助和跨语言翻译。",
    "向量检索结合语义嵌入能够提升信息检索的召回与准确率。",
]

embed_model_name = "BAAI/bge-small-zh-v1.5"
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

model_embed = SentenceTransformer(embed_model_name, device=device)
doc_embeddings = model_embed.encode(
    knowledge_base, normalize_embeddings=True
).astype("float32")

dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings)

tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
model_generate = AutoModelForCausalLM.from_pretrained(
    gen_model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model_generate.eval()


# ==============================================================================
# 1. 协同策略配置与动态参数计算
# ==============================================================================
@dataclass
class CollaborativeRAGConfig:
    top_k: int = 2
    max_top_k: int = 4
    score_threshold: float = 0.45  # 低于该余弦相似度视为知识库无可靠依据
    high_conf_threshold: float = 0.65  # 高置信度阈值
    base_temperature: float = 0.5
    max_new_tokens: int = 128


def compute_adaptive_generation_params(
    scores: np.ndarray,
    indices: np.ndarray,
    cfg: CollaborativeRAGConfig,
) -> Tuple[List[str], float, str, bool]:
    """
    根据检索得分动态联动生成参数与提示词约束：
    - 返回: (有效上下文列表, 动态温度, 系统提示词, 是否触发拒答)
    """
    valid_pairs: List[Tuple[float, str]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1 and idx < len(knowledge_base) and score >= cfg.score_threshold:
            valid_pairs.append((float(score), knowledge_base[int(idx)]))

    # 若没有任何文档达到最低相似度阈值，触发保守拒答，不浪费生成算力
    if not valid_pairs:
        return [], 0.1, "", True

    top_score = valid_pairs[0][0]
    contexts = [text for _, text in valid_pairs]

    # 高置信度：适度保留语言流畅度；中低置信度：压低 temperature 并强化严格约束
    if top_score >= cfg.high_conf_threshold:
        adaptive_temp = min(cfg.base_temperature, 0.5)
        strictness_note = "请依据参考内容清晰回答，可做适度归纳，但不要引入参考内容之外的事实。"
    else:
        adaptive_temp = min(cfg.base_temperature * 0.4, 0.2)
        strictness_note = (
            "参考内容与问题匹配度一般。请极其严格地仅使用参考内容中的信息作答；"
            "若无法直接得出答案，请明确说明参考内容不足，切勿猜测。"
        )

    return contexts, adaptive_temp, strictness_note, False


# ==============================================================================
# 2. 检索与生成协同执行函数
# ==============================================================================
def generate_with_chat_template(
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_new_tokens: int,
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
        gen_kwargs["top_p"] = 0.85

    with torch.no_grad():
        outputs = model_generate.generate(**inputs, **gen_kwargs)

    input_len = inputs.input_ids.shape[1]
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True).strip()


def collaborative_rag(
    query: str, cfg: CollaborativeRAGConfig, verbose: bool = False
) -> Dict[str, object]:
    query_vec = model_embed.encode([query], normalize_embeddings=True).astype("float32")

    # 首次检索
    scores, indices = index.search(query_vec, cfg.top_k)

    # 若首轮最高分低于阈值但仍高于硬下限（如 threshold - 0.12），尝试扩大召回窗口再判一次
    if (
        len(scores[0]) > 0
        and cfg.score_threshold - 0.12 <= scores[0][0] < cfg.score_threshold
        and cfg.max_top_k > cfg.top_k
    ):
        scores, indices = index.search(query_vec, cfg.max_top_k)

    contexts, adaptive_temp, strictness_note, abstained = (
        compute_adaptive_generation_params(scores, indices, cfg)
    )

    if abstained:
        answer = "根据当前知识库内容，暂无足够可靠的信息回答该问题。"
        if verbose:
            print(f"[拒答触发] 最高相似度={scores[0][0]:.4f} < 阈值={cfg.score_threshold}")
        return {
            "query": query,
            "answer": answer,
            "contexts": [],
            "top_score": float(scores[0][0]) if len(scores[0]) > 0 else 0.0,
            "adaptive_temperature": adaptive_temp,
            "abstained": True,
        }

    context_block = "\n".join(f"- {c}" for c in contexts)
    system_prompt = (
        "你是一个严谨的问答助手。" + strictness_note
    )
    user_prompt = f"参考内容：\n{context_block}\n\n问题：{query}"

    answer = generate_with_chat_template(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=adaptive_temp,
        max_new_tokens=cfg.max_new_tokens,
    )

    if verbose:
        print(
            f"[协同参数] top_score={scores[0][0]:.4f} | 命中数={len(contexts)} | "
            f"动态temperature={adaptive_temp:.2f}"
        )

    return {
        "query": query,
        "answer": answer,
        "contexts": contexts,
        "top_score": float(scores[0][0]),
        "adaptive_temperature": adaptive_temp,
        "abstained": False,
    }


# ==============================================================================
# 3. 联合参数评估与网格优化
# ==============================================================================
eval_dataset = [
    {
        "query": "如何使用Python进行数据科学研究？",
        "expected_doc_idx": 0,
        "expected_keywords": ["Python", "数据科学"],
        "should_answer": True,
    },
    {
        "query": "向量检索有什么作用？",
        "expected_doc_idx": 4,
        "expected_keywords": ["向量检索", "检索"],
        "should_answer": True,
    },
    {
        "query": "量子计算如何破解RSA加密？",  # 知识库外问题，期望触发拒答
        "expected_doc_idx": -1,
        "expected_keywords": [],
        "should_answer": False,
    },
]


def evaluate_config(cfg: CollaborativeRAGConfig) -> Dict[str, float]:
    retrieval_hits = 0
    answer_score_sum = 0.0

    for item in eval_dataset:
        res = collaborative_rag(item["query"], cfg, verbose=False)
        abstained = bool(res["abstained"])
        answer = str(res["answer"])
        contexts = list(res["contexts"])

        if item["should_answer"]:
            expected_text = knowledge_base[item["expected_doc_idx"]]
            if expected_text in contexts:
                retrieval_hits += 1

            if abstained:
                sample_score = 0.0
            else:
                kw_hits = sum(1 for kw in item["expected_keywords"] if kw in answer)
                kw_ratio = kw_hits / max(len(item["expected_keywords"]), 1)
                # 简单忠实度检查：回答中是否包含拒答词误伤，以及关键词覆盖情况
                sample_score = 0.5 * (1.0 if expected_text in contexts else 0.0) + 0.5 * kw_ratio
        else:
            # 库外问题：正确拒答给 1.0 分，强行编造给 0.0 分
            sample_score = 1.0 if abstained else 0.0

        answer_score_sum += sample_score

    n = len(eval_dataset)
    recall_at_k = retrieval_hits / sum(1 for x in eval_dataset if x["should_answer"])
    joint_score = answer_score_sum / n
    return {
        "recall_at_k": recall_at_k,
        "joint_score": joint_score,
    }


def optimize_joint_parameters() -> Tuple[CollaborativeRAGConfig, Dict[str, float]]:
    best_cfg: CollaborativeRAGConfig | None = None
    best_metrics: Dict[str, float] = {"recall_at_k": -1.0, "joint_score": -1.0}

    for top_k in [1, 2, 3]:
        for threshold in [0.35, 0.45, 0.55]:
            for base_temp in [0.2, 0.5, 0.8]:
                cfg = CollaborativeRAGConfig(
                    top_k=top_k,
                    max_top_k=max(top_k + 1, 3),
                    score_threshold=threshold,
                    base_temperature=base_temp,
                )
                metrics = evaluate_config(cfg)
                # 联合目标：优先保证整体协同得分，其次看检索召回
                objective = 0.7 * metrics["joint_score"] + 0.3 * metrics["recall_at_k"]
                best_obj = 0.7 * best_metrics["joint_score"] + 0.3 * best_metrics["recall_at_k"]

                if objective > best_obj:
                    best_cfg = cfg
                    best_metrics = metrics

    assert best_cfg is not None
    return best_cfg, best_metrics


if __name__ == "__main__":
    best_config, best_scores = optimize_joint_parameters()
    print("=== 联合调优结果 ===")
    print("最优配置:", best_config)
    print(f"评测指标: {best_scores}\n")

    print("=== 使用最优配置测试 ===")
    for sample in eval_dataset:
        out = collaborative_rag(sample["query"], best_config, verbose=True)
        print(f"问: {sample['query']}")
        print(f"答: {out['answer']}\n")
