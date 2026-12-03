import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 设备与模型初始化
device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model.eval()


# 2. 轻量本地知识库（可替换为 FAISS / Chroma / Milvus 等向量检索）
class SimpleKnowledgeBase:
    def __init__(self, docs: list[str]):
        self.docs = docs

    def search(self, query: str, top_k: int = 2) -> list[str]:
        # 提取查询中的有效词块做简单重叠打分，生产环境请替换为 Embedding + Rerank
        keywords = [w for w in query if len(w.strip()) > 0]
        scored = []
        for doc in self.docs:
            score = sum(1 for ch in keywords if ch in doc)
            scored.append((score, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for score, doc in scored[:top_k] if score > 0]


kb = SimpleKnowledgeBase([
    "多轮对话系统需要上下文管理、指代消解、意图识别与状态追踪等核心技术，以维持跨轮语义连贯。",
    "对话记忆常见方案包括滑动窗口截断、对话摘要压缩（Summary Memory）以及结构化槽位/事实状态表。",
    "多轮 RAG 在检索前先结合历史对话做 Query 改写（补全指代与省略），再用独立查询检索知识库并注入当前轮提示词。",
    "多轮对话常见落地场景包括智能客服、个人助理、医疗分诊预问诊与交互式教学辅导。",
])


# 3. 通用单次推理函数（严格使用原生 Chat Template）
def chat_complete(
    messages: list[dict[str, str]],
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.85,
    do_sample: bool = True,
) -> str:
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[-1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
        )

    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# 4. 指代消解 / 查询改写（让带“这种/那个/它”的追问变成独立检索词）
def rewrite_query(history: list[dict[str, str]], current_query: str, max_turns: int = 3) -> str:
    recent_turns = history[-(max_turns * 2) :]
    if not recent_turns:
        return current_query

    history_str = "\n".join(
        f"{'用户' if m['role'] == 'user' else '助手'}：{m['content']}"
        for m in recent_turns
    )
    rewrite_messages = [
        {
            "role": "system",
            "content": (
                "你是一个查询改写器。请结合最近对话历史，把用户的当前输入改写为语义完整、"
                "指代清晰的独立检索问题。不要回答问题，只输出改写后的查询词。"
            ),
        },
        {
            "role": "user",
            "content": f"对话历史：\n{history_str}\n\n当前输入：{current_query}\n独立检索查询：",
        },
    ]
    rewritten = chat_complete(
        rewrite_messages,
        max_new_tokens=64,
        temperature=0.2,
        do_sample=True,
    )
    return rewritten or current_query


# 5. 多轮 RAG 交互控制器（含滑动窗口记忆与拟人化回复约束）
class MultiTurnRAGSession:
    def __init__(self, knowledge_base: SimpleKnowledgeBase, max_history_turns: int = 4):
        self.kb = knowledge_base
        self.max_history_turns = max_history_turns
        self.system_prompt = (
            "你是一个自然、专业、有条理的对话助手。"
            "请结合对话上下文和提供的【参考资料】回答用户问题："
            "1. 语气自然连贯，像人类顾问一样承接上文，避免生硬套话；"
            "2. 事实与技术细节严格依据【参考资料】，资料未提及的内容不要编造；"
            "3. 信息不足或存在多种情况时，简明说明并适度追问确认。"
        )
        self.history: list[dict[str, str]] = []  # 仅存纯净的 user / assistant 对话轮次

    def _trimmed_history(self) -> list[dict[str, str]]:
        # 保留最近 max_history_turns 轮（每轮包含 user + assistant 共 2 条消息）
        keep_count = self.max_history_turns * 2
        return self.history[-keep_count:] if keep_count > 0 else []

    def step(self, user_input: str) -> dict[str, object]:
        # Step A: 结合历史改写当前 Query，提升含指代/省略提问的检索召回
        standalone_query = rewrite_query(self.history, user_input)

        # Step B: 检索相关知识片段
        retrieved_docs = self.kb.search(standalone_query, top_k=2)
        context_block = (
            "\n".join(f"- {doc}" for doc in retrieved_docs)
            if retrieved_docs
            else "- （未检索到直接相关的知识库条目）"
        )

        # Step C: 构造本轮发送给模型的 messages（历史轮次 + 带证据的当前轮）
        augmented_user_msg = (
            f"【参考资料】\n{context_block}\n\n"
            f"【用户当前问题】\n{user_input}"
        )
        messages = (
            [{"role": "system", "content": self.system_prompt}]
            + self._trimmed_history()
            + [{"role": "user", "content": augmented_user_msg}]
        )

        # Step D: 生成回复
        reply = chat_complete(messages, max_new_tokens=256, temperature=0.7, top_p=0.85)

        # Step E: 历史记忆中只保存纯净的 user_input 与 reply，防止检索资料污染后续上下文
        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": reply})

        return {
            "user_input": user_input,
            "rewritten_query": standalone_query,
            "retrieved_docs": retrieved_docs,
            "reply": reply,
        }


# 6. 运行多轮对话模拟
conversation_queries = [
    "你好，生成模型是如何工作的？",
    "能详细解释一下什么是多轮对话吗？",
    "多轮对话系统需要什么技术？",
    "这种系统如何记住之前的内容？",
    "能举个多轮对话的实际应用场景吗？",
    "谢谢解答，再见！",
]

session = MultiTurnRAGSession(kb, max_history_turns=4)

for round_num, query in enumerate(conversation_queries, 1):
    result = session.step(query)
    print(f"=== 第 {round_num} 轮 ===")
    print("用户输入：", result["user_input"])
    print("改写查询：", result["rewritten_query"])
    print("命中资料：", result["retrieved_docs"])
    print("模型回复：", result["reply"])
    print("-" * 40)
