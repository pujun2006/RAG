import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model.eval()


def default_retriever(query: str, top_k: int = 2) -> list[str]:
    """示例检索器：按关键词匹配知识库片段，可替换为真实向量检索或混合检索"""
    kb = [
        "项目定位：构建企业级本地知识问答与智能工作流助手，控制首字延迟与部署成本。",
        "技术选型：采用混合检索（向量检索 + 关键词检索）配合重排与结构化状态机，支持本地与云端模型切换。",
        "实施周期与预算：分三期推进，共约 12 周；核心算力与开发人力预算控制在可控范围内，按里程碑验收。",
        "验收指标：准确率、引用可溯源率、平均响应延迟与任务完成率作为核心评估口径。",
    ]
    query_terms = [w for w in query if len(w.strip()) > 0]
    scored = []
    for doc in kb:
        score = sum(1 for ch in query_terms if ch in doc)
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for score, doc in scored[:top_k] if score > 0] or kb[:1]


def chat_generate(
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.4,
    top_p: float = 0.85,
) -> str:
    """使用 Instruct 聊天模板生成回复，避免纯文本拼接导致指令遵循下降"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded = tokenizer(text, return_tensors="pt").to(device)
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
        )

    gen_ids = outputs[0][input_ids.shape[-1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def plan_subtasks(task: str, max_steps: int = 5) -> list[str]:
    """第 1 步：根据复杂任务动态规划子步骤"""
    system_prompt = "你是严谨的任务规划助手，负责将复杂任务拆分为有先后依赖的原子化子步骤。"
    user_prompt = (
        f"复杂任务：{task}\n"
        f"请将其拆分为不超过 {max_steps} 个清晰、不重叠、按执行顺序排列的子步骤。\n"
        "每行一个子步骤，不要输出多余解释。"
    )
    raw = chat_generate(system_prompt, user_prompt, max_new_tokens=200, temperature=0.3)
    steps = [line.strip("- 123456789.、\t") for line in raw.splitlines() if line.strip()]
    return steps[:max_steps] if steps else [
        "明确项目背景、核心痛点与建设目标",
        "设计系统架构与关键技术实现方案",
        "制定分阶段实施计划、资源与预算安排",
        "定义预期成果、评估指标与风险应对",
    ]


def verify_and_refine(
    task: str,
    step: str,
    evidence: list[str],
    draft: str,
    confirmed_facts: list[str],
) -> str:
    """第 3 步：针对当前步骤草稿做一致性与证据对齐校验"""
    system_prompt = "你是质量审核助手，负责检查单步输出是否紧扣子目标、与已确认事实一致，并剔除无依据的空话。"
    user_prompt = (
        f"总任务：{task}\n"
        f"当前子步骤：{step}\n"
        f"已确认全局要点：\n" + ("\n".join(f"- {f}" for f in confirmed_facts) or "- 无") + "\n"
        f"检索参考证据：\n" + "\n".join(f"- {e}" for e in evidence) + "\n"
        f"当前草稿：\n{draft}\n\n"
        "请输出修订后的最终段落（保持精炼、具体、前后一致，直接给出正文）："
    )
    return chat_generate(system_prompt, user_prompt, max_new_tokens=260, temperature=0.3)


def multi_step_rag_generation(
    initial_task: str,
    retriever_fn=default_retriever,
    max_steps: int = 5,
):
    """多步骤生成主循环：规划 -> 检索与局部分步生成 -> 校验与状态累积 -> 全局整合"""
    steps = plan_subtasks(initial_task, max_steps=max_steps)
    print("=== 规划出的子步骤 ===")
    for idx, s in enumerate(steps, 1):
        print(f"{idx}. {s}")

    confirmed_facts: list[str] = []
    step_outputs: list[tuple[str, str]] = []

    for idx, step in enumerate(steps, start=1):
        print(f"\n--- 执行第 {idx}/{len(steps)} 步：{step} ---")

        # 1. 定向检索当前子步骤所需证据
        query = f"{initial_task} {step}"
        evidences = retriever_fn(query, top_k=2)

        # 2. 基于“已确认事实 + 当前检索证据”生成当前步骤草稿
        exec_system = "你是专业方案撰写助手，只围绕当前子步骤输出高质量内容，避免重复前面已详述的背景。"
        exec_user = (
            f"总任务：{initial_task}\n"
            f"已确认的核心要点：\n" + ("\n".join(f"- {f}" for f in confirmed_facts) or "- 尚未确立") + "\n"
            f"检索到的参考资料：\n" + "\n".join(f"- {e}" for e in evidences) + "\n"
            f"请完成当前子步骤：【{step}】"
        )
        draft = chat_generate(exec_system, exec_user, max_new_tokens=260, temperature=0.5)

        # 3. 反思校验与修订
        refined = verify_and_refine(initial_task, step, evidences, draft, confirmed_facts)
        step_outputs.append((step, refined))
        print("修订后内容：\n", refined)

        # 4. 提取精炼摘要写入全局状态，防止原始长文本无限膨胀
        summary_prompt = (
            f"请用 1~2 句话提炼以下内容中最关键的事实或决策约束：\n{refined}"
        )
        fact_summary = chat_generate(
            "你是信息提炼助手，输出客观、简短的要点。",
            summary_prompt,
            max_new_tokens=80,
            temperature=0.2,
        )
        if fact_summary:
            confirmed_facts.append(f"[{step}] {fact_summary}")

    # 5. 全局整合输出
    print("\n" + "=" * 40)
    print("=== 最终整合文档 ===")
    combined_sections = "\n\n".join(f"### {title}\n{body}" for title, body in step_outputs)
    final_system = "你是资深技术文档主编，负责将各阶段已校验内容整合成结构清晰、口径统一的完整文档。"
    final_user = (
        f"任务目标：{initial_task}\n"
        f"以下是各阶段已完成的子模块内容：\n\n{combined_sections}\n\n"
        "请统一术语与时间/资源口径，输出一份条理清晰、无明显重复的完整最终版本。"
    )
    final_doc = chat_generate(final_system, final_user, max_new_tokens=600, temperature=0.35)
    print(final_doc)
    return final_doc


if __name__ == "__main__":
    multi_step_rag_generation("编写一份详细的企业级智能问答系统项目提案")
