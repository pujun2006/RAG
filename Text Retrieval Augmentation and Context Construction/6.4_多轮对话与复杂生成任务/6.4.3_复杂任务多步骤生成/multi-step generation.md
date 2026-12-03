multi-step generation.py为一个具备**子任务规划、定向检索、局部生成、反思校验、状态压缩与全局整合**的五阶段多步 RAG 生成流水线。

---

## 一、 底层模型与推理调用层

* **设备与精度配置：** 根据 `torch.cuda.is_available()` 自动选择 `cuda` 或 `cpu`，并在 GPU 下使用 `torch.float16` 降低显存占用；随后调用 `model.eval()` 关闭训练态行为。
* **Pad Token 兜底：** 部分 causal language model（因果语言模型）未预设 `pad_token_id`，代码显式回退到 `tokenizer.eos_token_id`，避免批量或带 `attention_mask` 推理时告警或异常。
* **Chat Template 与 Attention Mask：** `chat_generate` 封装了 `tokenizer.apply_chat_template(..., add_generation_prompt=True)`，将 `system` 和 `user` 消息格式化为 `Qwen2.5-0.5B-Instruct` 期望的对话模板，同时显式传入 `attention_mask` 并仅切片 `outputs[0][input_ids.shape[-1]:]` 解码新增 Token，避免把 Prompt 一起打印出来。
* **温度分层控制：** 规划、校验、提炼等偏重结构与一致性的环节使用较低 `temperature`（0.2~0.35）提高确定性；初稿生成使用中等 `temperature`（0.5）保留一定表达丰富度。

---

## 二、 检索与任务规划模块

* **`default_retriever`（可替换检索接口）：** 当前使用字符级重合度打分并返回 `top_k` 知识库条目，作为本地可跑通的占位检索器。实际接入 RAG 时，可直接替换为向量相似度检索、BM25 关键词检索或“检索 + 重排”函数，只需保持 `(query, top_k) -> list[str]` 的输入输出约定即可。
* **`plan_subtasks`（动态子任务拆解）：** 不再硬编码步骤数组，而是先让模型根据 `initial_task` 拆解出不超过 `max_steps` 个有依赖顺序的子步骤，按行清洗编号与空白符；若模型输出为空或格式异常，则回退到默认步骤列表保证鲁棒性。

---

## 三、 五阶段执行闭环（`multi_step_rag_generation`）

1. **定向检索：** 在每个子步骤循环内，拼接 `initial_task` 与当前 `step` 构造查询词调用 `retriever_fn`，只拉取与当前子目标相关的参考证据，而不是一次性灌入全量背景。
2. **局部草稿生成：** 向执行模型提供三类信息——总任务、已确认的核心要点（`confirmed_facts`）与当前子步骤的检索证据，要求只聚焦当前子步骤输出草稿，减少跨段重复。
3. **反思校验与修订（`verify_and_refine`）：** 独立调用审核角色，对照总任务、当前子步骤、已确认全局要点与检索证据审查草稿，剔除空泛表述或与前文冲突的设定，输出修订后的段落。
4. **状态压缩与事实沉淀：** 每一步完成后，不把整段长文直接塞进后续所有提示词，而是用摘要提示词提炼 1~2 句关键事实或决策约束存入 `confirmed_facts`，控制上下文长度增长并降低噪声累积。
5. **全局整合：** 所有子步骤结束后，将各阶段已校验正文汇总交给主编角色，统一术语、时间与资源口径，消除相邻段落衔接生硬或重复表述，生成最终完整文档。

---

## 四、 运行结果
<img width="880" height="688" alt="01a579e9-45a8-4e19-b9c9-3f58fb50369e" src="https://github.com/user-attachments/assets/993b899d-44f3-41c1-be3b-075291b43a9c" />
<img width="881" height="626" alt="3d14abe1-cac2-408e-a546-8db0a0795e5f" src="https://github.com/user-attachments/assets/3911a8d3-81c1-4345-932f-acc8b0662702" />
<img width="968" height="553" alt="afeb3319-9586-4985-b71a-479f0a27e8df" src="https://github.com/user-attachments/assets/d3135e98-6bb8-46b6-8b4d-fbf8e3a6b1a3" />
<img width="785" height="498" alt="490a9814-7849-40eb-bc87-95bbd88304d6" src="https://github.com/user-attachments/assets/d2a9569d-dc52-4b99-9a3c-cee32b1a9490" />
<img width="1399" height="419" alt="e3e10060-e79e-495b-820d-e345583c6f51" src="https://github.com/user-attachments/assets/a757b8fa-588a-4b16-b4c6-8a69254960f0" />
<img width="1135" height="655" alt="8e333a9d-1777-42b0-984e-0b65e65d7b2a" src="https://github.com/user-attachments/assets/d5629725-1cca-4ef6-8ff7-3e7588d64c68" />






---
## 五、 当前实现的边界与可继续演进方向

* **检索查询仍偏静态：** 目前每步用 `f"{initial_task} {step}"` 直接检索一次，尚未加入“证据不足时改写查询二次检索”的缺口判定循环。
* **校验以文本自检为主：** `verify_and_refine` 依赖模型自身审稿，对小参数模型而言仍可能出现“自圆其说”；若用于生产环境，建议补充显式的证据引用校验或规则/schema 校验。
