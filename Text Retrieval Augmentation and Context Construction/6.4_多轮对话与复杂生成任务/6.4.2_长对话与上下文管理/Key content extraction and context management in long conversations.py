import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model.eval()


def count_messages_tokens(messages: list[dict]) -> int:
    """统计整组对话消息在 Chat Template 下的 Token 总数"""
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return len(tokenizer.encode(prompt_text))


def summarize_messages(older_messages: list[dict], prev_summary: str = "") -> str:
    """将超出保留窗口的早期对话压缩为滚动摘要"""
    history_lines = []
    if prev_summary:
        history_lines.append(f"此前摘要：{prev_summary}")
    for msg in older_messages:
        role_cn = "用户" if msg["role"] == "user" else "助手"
        history_lines.append(f"{role_cn}：{msg['content']}")

    summary_prompt_msgs = [
        {
            "role": "system",
            "content": "你是对话摘要器。请将以下多轮对话压缩为简洁客观的要点，保留关键事实、约束条件与未决问题，不要编造。",
        },
        {
            "role": "user",
            "content": "\n".join(history_lines),
        },
    ]
    text = tokenizer.apply_chat_template(
        summary_prompt_msgs, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def build_managed_context(
    system_prompt: str,
    messages: list[dict],
    summary: str,
    max_history_tokens: int = 260,
    keep_recent_turns: int = 2,
    retrieved_context: str = "",
) -> tuple[list[dict], list[dict], str]:
    """
    上下文管理器：
    1. 保留最近 keep_recent_turns 轮（每轮含 user + assistant）完整消息，不从 Token 中间硬切；
    2. 超出 max_history_tokens 时，把更早的消息归入滚动摘要；
    3. 组装最终送入生成模型的 messages（可挂载 RAG 检索结果）。
    """
    keep_count = keep_recent_turns * 2
    if len(messages) > keep_count:
        archivable = messages[:-keep_count]
        recent = messages[-keep_count:]
        # 仅当近期消息本身加上摘要仍偏长或历史轮次较多时更新摘要
        if count_messages_tokens(recent) + len(tokenizer.encode(summary)) > max_history_tokens:
            summary = summarize_messages(archivable, prev_summary=summary)
        messages = recent

    # 若单靠 recent 仍超过预算，则从最旧的 recent 消息开始按整条剔除（始终至少保留最后 1 条 user）
    while len(messages) > 1:
        probe = [{"role": "system", "content": system_prompt}]
        if summary:
            probe.append({"role": "system", "content": f"历史对话摘要：{summary}"})
        probe.extend(messages)
        if count_messages_tokens(probe) <= max_history_tokens:
            break
        messages = messages[1:]

    final_messages = [{"role": "system", "content": system_prompt}]
    if summary:
        final_messages.append(
            {"role": "system", "content": f"【早期对话摘要】\n{summary}"}
        )
    if retrieved_context:
        # RAG 场景下将检索证据作为独立上下文块注入，与对话历史区分
        final_messages.append(
            {
                "role": "system",
                "content": f"【参考知识库片段】\n{retrieved_context}\n请优先依据上述参考片段回答，历史对话仅用于理解上下文。",
            }
        )
    final_messages.extend(messages)
    return final_messages, messages, summary


def generate_reply(final_messages: list[dict], max_new_tokens: int = 120) -> str:
    prompt_text = tokenizer.apply_chat_template(
        final_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_p=0.85,
            temperature=0.7,
            repetition_penalty=1.1,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# === 多轮长对话模拟 ===
system_prompt = "你是一个严谨的 AI 助手，回答简洁清晰，并注意前后轮次的上下文关联。"
conversation_history: list[dict] = []
rolling_summary = ""

user_queries = [
    "生成模型如何在长对话中保持上下文记忆？",
    "如果对话超过上下文窗口长度，滑动窗口和摘要分别有什么缺陷？",
    "在 RAG 系统中，历史对话应该先改写 Query 还是直接用于检索？",
    "结合前两轮的内容，给我一个低显存下的上下文管理组合方案。",
    "总结一下我们刚才讨论的核心权衡点。",
]

for turn_idx, query in enumerate(user_queries, start=1):
    conversation_history.append({"role": "user", "content": query})

    # 如接入 RAG，可在此处先用 query + 近期上下文改写独立检索词，再查向量库填入 retrieved_context
    managed_msgs, conversation_history, rolling_summary = build_managed_context(
        system_prompt=system_prompt,
        messages=conversation_history,
        summary=rolling_summary,
        max_history_tokens=320,
        keep_recent_turns=2,
        retrieved_context="",
    )

    reply = generate_reply(managed_msgs, max_new_tokens=120)
    conversation_history.append({"role": "assistant", "content": reply})

    print(f"=== 第 {turn_idx} 轮 ===")
    print("用户：", query)
    print("助手：", reply)
    print(f"当前保留消息数：{len(conversation_history)} | 摘要长度：{len(rolling_summary)} 字符")
    print("-" * 40)

print("\n=== 滚动摘要状态 ===")
print(rolling_summary or "（无）")
