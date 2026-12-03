import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoTokenizer, pipeline


class ContextAwareRAG:
    """支持阈值过滤、去重、Token 预算控制与多轮历史的 RAG 上下文构建与生成管线"""

    def __init__(
        self,
        embed_model_name: str = "bert-base-chinese",
        gen_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 1. 一次性加载并缓存 Embedding 模型与分词器
        self.embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
        self.embed_model = AutoModel.from_pretrained(embed_model_name).to(self.device)
        self.embed_model.eval()

        # 2. 一次性加载并缓存生成模型与分词器
        self.gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.generator = pipeline(
            "text-generation",
            model=gen_model_name,
            tokenizer=self.gen_tokenizer,
            dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        )

    def encode_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """批量生成文本向量（带 Attention Mask 的 Mean Pooling + 可选 L2 归一化）"""
        if not texts:
            return np.empty((0, 768), dtype=np.float32)

        inputs = self.embed_tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            mask = inputs["attention_mask"].unsqueeze(-1)
            sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
            sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
            embeddings = sum_embeddings / sum_mask

            if normalize:
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()

    def count_tokens(self, text: str) -> int:
        """估算文本在生成模型分词器下的 Token 数量"""
        if not text:
            return 0
        return len(self.gen_tokenizer.encode(text, add_special_tokens=False))

    def select_and_deduplicate(
        self,
        query: str,
        corpus_texts: list[str],
        corpus_embeddings: np.ndarray,
        top_n: int = 3,
        min_similarity: float = 0.2,
        dedup_threshold: float = 0.92,
    ) -> list[tuple[str, float]]:
        """
        基于余弦相似度筛选 Top-N 证据：
        1. 过滤低于 min_similarity 的弱相关片段
        2. 剔除与已选证据高度相似的冗余片段
        3. 按相关度从高到低排序返回
        """
        if not corpus_texts or len(corpus_embeddings) == 0:
            return []

        query_emb = self.encode_texts([query], normalize=True)
        scores = cosine_similarity(query_emb, corpus_embeddings)[0]

        # 按相似度降序排列索引
        sorted_indices = np.argsort(scores)[::-1]

        selected_indices: list[int] = []
        results: list[tuple[str, float]] = []

        for idx in sorted_indices:
            score = float(scores[idx])
            if score < min_similarity:
                continue

            # 冗余去重：若与已选片段向量余弦相似度过高，则跳过
            if selected_indices:
                cand_emb = corpus_embeddings[idx : idx + 1]
                chosen_embs = corpus_embeddings[selected_indices]
                max_sim_to_chosen = float(np.max(cosine_similarity(cand_emb, chosen_embs)))
                if max_sim_to_chosen >= dedup_threshold:
                    continue

            selected_indices.append(int(idx))
            results.append((corpus_texts[idx], score))

            if len(results) >= top_n:
                break

        return results

    def build_context(
        self,
        ranked_chunks: list[tuple[str, float]],
        history: list[dict[str, str]] | None = None,
        max_evidence_tokens: int = 400,
        max_history_tokens: int = 300,
    ) -> tuple[str, str]:
        """按 Token 预算裁剪多轮历史与参考证据，生成边界清晰的上下文文本"""
        # 1. 参考证据组装（按相关度降序排列，高相关度居前，同时受 Token 预算约束）
        evidence_lines: list[str] = []
        used_ev_tokens = 0
        for i, (chunk, score) in enumerate(ranked_chunks, start=1):
            line = f"[参考 {i} | 相关度 {score:.4f}] {chunk.strip()}"
            line_tokens = self.count_tokens(line)
            if used_ev_tokens + line_tokens > max_evidence_tokens:
                break
            evidence_lines.append(line)
            used_ev_tokens += line_tokens

        evidence_text = (
            "\n".join(evidence_lines)
            if evidence_lines
            else "未检索到满足相关度阈值的参考信息。"
        )

        # 2. 多轮历史组装（从最近一轮往前累加，在 Token 预算内保留最近对话）
        history_lines_rev: list[str] = []
        used_hist_tokens = 0
        if history:
            for turn in reversed(history):
                role_cn = "用户" if turn.get("role") == "user" else "助手"
                content = turn.get("content", "").strip()
                if not content:
                    continue
                line = f"{role_cn}：{content}"
                line_tokens = self.count_tokens(line)
                if used_hist_tokens + line_tokens > max_history_tokens:
                    break
                history_lines_rev.append(line)
                used_hist_tokens += line_tokens

        history_lines = list(reversed(history_lines_rev))
        history_text = "\n".join(history_lines) if history_lines else "无"

        return history_text, evidence_text

    def generate_answer(
        self,
        query: str,
        evidence_text: str,
        history_text: str = "无",
        max_new_tokens: int = 200,
    ) -> str:
        """使用 Chat Template 组装系统约束、历史、证据与问题并生成回答"""
        system_prompt = (
            "你是一个严谨的中文技术助手。"
            "请优先结合【历史对话】与【参考证据】回答【当前问题】；"
            "若参考证据不足或未提及相关细节，请明确说明不确定或未提及，不要臆测编造。"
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

        rendered_prompt = self.gen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        pad_id = (
            self.gen_tokenizer.pad_token_id
            if self.gen_tokenizer.pad_token_id is not None
            else self.gen_tokenizer.eos_token_id
        )

        outputs = self.generator(
            rendered_prompt,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
        )

        full_text = outputs[0]["generated_text"]
        if full_text.startswith(rendered_prompt):
            return full_text[len(rendered_prompt) :].strip()
        return full_text.strip()


if __name__ == "__main__":
    retrieved_texts = [
        "生成模型的关键在于理解上下文并生成自然语言。",
        "多轮对话系统需要构建连续的语义链条。",
        "大模型通过深度学习实现复杂的语义理解。",
        "信息筛选可以有效提高生成内容的准确性和逻辑性。",
        "上下文的重组有助于多轮对话中保持一致性。",
        "多轮对话需要维护历史状态与语义连贯，使上下文在轮次间保持一致。",  # 语义高度相似的冗余示例
    ]

    chat_history = [
        {"role": "user", "content": "我们在做中文多轮对话系统，经常遇到上下文断裂的问题。"},
        {"role": "assistant", "content": "建议结合历史状态维护与相关知识检索来保持上下文连贯。"},
    ]

    query = "如何在对话系统中构建连续的上下文？"

    rag = ContextAwareRAG(
        embed_model_name="bert-base-chinese",
        gen_model_name="Qwen/Qwen2.5-0.5B-Instruct",
    )

    # 离线/预计算语料向量（实际生产中通常存入向量库或本地缓存）
    corpus_embeddings = rag.encode_texts(retrieved_texts, normalize=True)

    # 筛选与去重（演示阶段可适当调低 min_similarity，生产环境建议结合 Reranker 或实测调优）
    ranked_chunks = rag.select_and_deduplicate(
        query=query,
        corpus_texts=retrieved_texts,
        corpus_embeddings=corpus_embeddings,
        top_n=3,
        min_similarity=0.0,
        dedup_threshold=0.92,
    )

    history_text, evidence_text = rag.build_context(
        ranked_chunks=ranked_chunks,
        history=chat_history,
        max_evidence_tokens=400,
        max_history_tokens=300,
    )

    print("=== 历史对话 ===")
    print(history_text)
    print("\n=== 筛选与重组后的参考证据 ===")
    print(evidence_text)

    answer = rag.generate_answer(
        query=query,
        evidence_text=evidence_text,
        history_text=history_text,
        max_new_tokens=200,
    )

    print("\n=== 模型回答 ===")
    print(answer)
