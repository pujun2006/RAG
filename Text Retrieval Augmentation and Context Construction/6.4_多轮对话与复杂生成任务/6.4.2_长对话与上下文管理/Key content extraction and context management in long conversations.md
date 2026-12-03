Key content extraction and context management in long conversations.py代码围绕 **`Qwen/Qwen2.5-0.5B-Instruct`** 构建了一个“结构化消息 + 滑动窗口 + 滚动摘要 + RAG 证据隔离”的多轮上下文管理器。整体思路不是简单拼接字符串和硬切 Token，而是把对话历史拆分为可精确计费、可分层压缩、可按需注入的结构化单元。

---

### 一、 核心模块拆解

#### 1. 模型加载与推理模式初始化

* 使用 `AutoTokenizer` 与 `AutoModelForCausalLM` 加载 `Qwen/Qwen2.5-0.5B-Instruct`，根据 `torch.cuda.is_available()` 自动选择 `float16` 或 `float32`。
* 调用 `model.eval()` 关闭 Dropout 等训练态行为，配合 `torch.no_grad()` 减少推理阶段的显存开销。

#### 2. Token 精确统计：`count_messages_tokens`

* **做法：** 先通过 `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)` 渲染出完整对话模板文本，再用 `tokenizer.encode(...)` 统计长度。
* **意义：** 直接统计纯文本字符或单条消息往往低估特殊角色标记（如 Qwen 的 `<|im_start|>`、`<|im_end|>`）带来的开销。按模板渲染后统计，才能对齐模型真实看到的 Token 预算。

#### 3. 历史压缩器：`summarize_messages`

* **触发与输入：** 接收超出保留窗口的早期消息 `older_messages` 以及上一轮累积的 `prev_summary`。
* **提示词设计：** 构造独立的系统指令，要求模型提炼“关键事实、约束条件与未决问题”，避免编造，并拼接 `prev_summary` 实现**增量滚动摘要**。
* **解码策略：** 使用 `do_sample=False`（贪心解码）和 `outputs[0][inputs["input_ids"].shape[-1]:]` 只截取新生成摘要，尽量保证摘要稳定、客观且不混入提示词。

#### 4. 上下文核心调度器：`build_managed_context`

这是整段代码最关键的函数，采用**两级兜底**控制上下文长度，并返回 `(final_messages, messages, summary)` 三元组：

1. **近期原文保留与摘要归档：**
* `keep_count = keep_recent_turns * 2`（一问一答算 1 轮，共 2 条消息）。
* 当 `len(messages) > keep_count` 时，将 `messages[:-keep_count]` 视为可归档的早期历史，仅当“近期原文 Token 数 + 现有摘要 Token 数”超过 `max_history_tokens` 时才调用 `summarize_messages` 更新摘要，避免每轮无意义地重复生成摘要。


2. **超预算时的整条剔除兜底：**
* 即使只剩 `recent` 消息，若加上 `system_prompt` 与 `summary` 后仍超过 `max_history_tokens`，则通过 `while len(messages) > 1` 从最旧的消息开始**整条移除**，直到满足预算或只剩最后一条用户输入，防止把单条消息或当前提问截断。


3. **分层组装 `final_messages`：**
* 第 1 层：全局 `system_prompt`。
* 第 2 层：若存在 `summary`，以独立 `system` 消息注入 `【早期对话摘要】`。
* 第 3 层：若传入 `retrieved_context`（RAG 检索结果），以独立 `system` 消息注入 `【参考知识库片段】`，并显式声明“优先依据参考片段回答，历史对话仅用于理解上下文”。
* 第 4 层：追加保留下来的 `recent` 原文消息。



#### 5. 回复生成器：`generate_reply`

* 传入 `build_managed_context` 产出的 `final_messages`，设置 `add_generation_prompt=True` 引导模型接续生成助手回复。
* 采样参数采用 `do_sample=True`、`top_p=0.85`、`temperature=0.7` 与 `repetition_penalty=1.1`，在保证回答自然多样性的同时抑制局部重复输出。

---

### 二、 主循环执行流程

1. **追加用户输入：** 每轮开始先将当前 `query` 以 `{"role": "user", "content": query}` 追加到 `conversation_history`。
2. **构建受控上下文：** 调用 `build_managed_context(...)` 得到裁剪后的 `conversation_history`、更新后的 `rolling_summary` 以及最终送入模型的 `managed_msgs`。
3. **生成并回写助手回复：** 调用 `generate_reply(managed_msgs)` 得到 `reply`，再把 `{"role": "assistant", "content": reply}` 写回 `conversation_history`，供下一轮继续滑动与归档。

---

### 三、 运行结果
<img width="1375" height="566" alt="c0e4dab6-e514-4b6a-89a0-86042e516492" src="https://github.com/user-attachments/assets/90467e10-d7c3-496a-9ae7-128551e35acf" />
<img width="1739" height="250" alt="a39bd79a-5feb-4dbf-8c2f-0538d3a38d09" src="https://github.com/user-attachments/assets/f5edcecd-2bb0-4c71-8eac-0f43e82ac597" />


---
### 四、 当前代码的潜在边界与可继续演进方向

* **摘要触发条件较保守：** 当前只有在 `count_messages_tokens(recent) + len(tokenizer.encode(summary)) > max_history_tokens` 时才刷新摘要；如果早期对话轮次很多但 `recent` 很短，早期新信息可能延迟进入摘要。实际工程中也可在 `len(archivable) >= 2` 且累计新消息达到一定轮次时主动触发。
* **未包含独立的 Query 改写步骤：** 主循环注释中预留了 `retrieved_context` 注入位；若接入真实向量库，建议在 `build_managed_context` 之前先用 `rolling_summary` + 最近 1～2 轮对话把含指代的 `query` 改写为独立检索词，再执行检索。
* **小参数模型摘要稳定性：** `Qwen2.5-0.5B-Instruct` 参数量较小，在多轮长文本摘要时偶尔可能漏掉精确数字或出现概括偏差，生产环境通常可用单独的小模型/提示词约束或结构化 KV 状态补充。
