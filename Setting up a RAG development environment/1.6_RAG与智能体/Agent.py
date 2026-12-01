import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. 知识库与向量检索层（RAG 的“找资料”部分）
class VectorRetriever:
    def __init__(self, documents: list[str]):
        self.documents = documents
        self.vectorizer = TfidfVectorizer()
        # 将文档库编码为向量矩阵（实际项目中可替换为 Embedding 模型 + FAISS/向量库）
        self.doc_vectors = self.vectorizer.fit_transform(documents)

    def search(self, query: str, top_k: int = 2) -> list[dict]:
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_vectors)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "doc_id": int(idx),
                "score": float(scores[idx]),
                "content": self.documents[idx],
            })
        return results


# 2. 生成层（RAG 的“读资料并作答”部分，可替换为 GPT2LMHeadModel 或指令模型）
class AnswerGenerator:
    def generate(self, question: str, contexts: list[str]) -> str:
        if not contexts:
            return f"未检索到与“{question}”相关的知识库内容，无法给出可靠依据。"

        joined_ctx = "\n".join(f"- {c}" for c in contexts)
        return (
            f"【问题】{question}\n"
            f"【参考依据】\n{joined_ctx}\n"
            f"【综合回答】基于上述检索到的资料，关于“{question}”的核心要点已整理如上。"
        )


# 3. 智能体层（负责任务拆解、工具调用与多轮检索闭环）
class RagAgent:
    def __init__(self, retriever: VectorRetriever, generator: AnswerGenerator):
        self.retriever = retriever
        self.generator = generator
        self.memory: list[dict] = []  # 记录执行轨迹/观察结果

    def plan_subqueries(self, user_query: str) -> list[str]:
        """简单规划：若问题包含“和/与/对比”等连接词，拆分为多步检索"""
        for sep in ["和", "与", "对比", "以及"]:
            if sep in user_query:
                parts = [p.strip() for p in user_query.split(sep) if p.strip()]
                if len(parts) >= 2:
                    return parts
        return [user_query]

    def run(self, user_query: str, top_k: int = 2, min_score: float = 0.05) -> str:
        subqueries = self.plan_subqueries(user_query)
        collected_docs: dict[int, str] = {}

        # 感知与行动循环：逐个子问题调用检索工具并检查相关性
        for sub_q in subqueries:
            hits = self.retriever.search(sub_q, top_k=top_k)
            valid_hits = [h for h in hits if h["score"] >= min_score]

            # 观察与反思：若初次检索得分过低，尝试改写关键词做一次补充检索
            if not valid_hits:
                fallback_q = sub_q.replace("是什么", "").replace("怎么", "").strip()
                hits = self.retriever.search(fallback_q, top_k=top_k)
                valid_hits = [h for h in hits if h["score"] >= min_score]

            for h in valid_hits:
                collected_docs[h["doc_id"]] = h["content"]

            self.memory.append({
                "subquery": sub_q,
                "hits_count": len(valid_hits),
            })

        # 将去重后的证据交给生成器产出最终回答
        final_answer = self.generator.generate(user_query, list(collected_docs.values()))
        return final_answer


if __name__ == "__main__":
    kb_docs = [
        "向量检索通过将文本映射为高维向量，利用相似度计算召回语义相关的文档片段，缓解大模型知识静态与幻觉问题。",
        "智能体具备规划、工具调用、记忆与多轮反思能力，可根据任务目标动态决定调用检索接口、数据库或外部 API。",
        "混合检索通常结合关键词检索与向量检索，再通过重排模型提升上下文信噪比。",
        "在企业应用中，RAG 常作为智能体的知识查询工具，而智能体则负责复杂问题的拆解与多轮取证。",
    ]

    retriever = VectorRetriever(kb_docs)
    generator = AnswerGenerator()
    agent = RagAgent(retriever, generator)

    response = agent.run("RAG 和智能体在系统中的分工是什么？")
    print(response)
    print("\n【Agent 执行轨迹】", agent.memory)
