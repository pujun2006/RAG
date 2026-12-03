Dynamic Context Construction.py代码围绕 **`MultiTurnRAGSession`（多轮 RAG 交互控制器）** 重构了整个对话闭环，把原本“纯字符串拼接 + 无知识库”的脚本，升级为包含**标准对话模板、指代消解改写、知识检索注入、滑动窗口记忆、纯净历史沉淀**的模块化结构。

---

### 一、 核心模块拆解说明

#### 1. 模型与设备初始化（第 1 部分）

* 自动检测 `cuda` 与 `float16` / `float32`，加载 `Qwen/Qwen2.5-0.5B-Instruct` 及其分词器。
* 调用 `model.eval()` 切换到推理评估模式，关闭 Dropout 等训练态行为，保证多轮推理稳定。

#### 2. 本地知识库检索器 `SimpleKnowledgeBase`（第 2 部分）

* 提供统一的 `.search(query, top_k=2)` 接口，接收改写后的独立查询并返回最相关的知识片段列表。
* 当前用字符重叠计数做最小可运行示例，**便于离线直接跑通**；工程落地时可将内部实现替换为向量数据库检索（如 FAISS、Chroma、Milvus）或“向量召回 + Cross-Encoder 重排”。

#### 3. 通用单次推理函数 `chat_complete`（第 3 部分）

* **原生 Chat Template 对齐**：接收标准 `messages` 列表（`[{"role": "system"|"user"|"assistant", "content": "..."}]`），通过 `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)` 自动套用 Qwen2.5 的对话标记与角色边界，避免手写 `"用户：...\n模型："` 导致的格式错乱或自问自答。
* **增量解码与采样控制**：记录 `input_len = inputs["input_ids"].shape[-1]`，仅截取 `outputs[0][input_len:]` 解码输出；支持传入 `temperature`、`top_p`、`do_sample`，让“查询改写”与“拟人化生成”使用不同的采样策略。

#### 4. 指代消解与查询改写 `rewrite_query`（第 4 部分）

* **为什么单独写改写函数**：用户追问常带“这种系统”“它”“上面那个”等指代或省略，直接拿原句去检索很容易召回偏差。
* **实现细节**：
* 只取最近 `max_turns` 轮历史（`history[-(max_turns * 2):]`）拼成可读历史文本，既提供指代线索，又避免早期无关话题干扰。
* 使用较低的 `temperature=0.2` 并要求“只输出改写后的查询词，不要回答问题”，让改写结果更稳定、聚焦。
* 若改写结果为空，自动回退到 `current_query`，保证鲁棒性。



#### 5. 多轮 RAG 交互控制器 `MultiTurnRAGSession`（第 5 部分）

这是整段代码的调度核心，每调用一次 `step(user_input)` 都会按顺序执行 5 个步骤：

1. **Step A（查询改写）**：调用 `rewrite_query(self.history, user_input)` 得到语义自洽的 `standalone_query`。
2. **Step B（知识检索）**：用 `standalone_query` 调用 `self.kb.search(...)` 召回 Top-K 文档并格式化为 `【参考资料】`；若无命中则给出明确占位提示，防止模型误把空白当成答案。
3. **Step C（本轮消息组装）**：将 `system_prompt`、裁剪后的历史对话（`_trimmed_history()`）以及拼接了 `【参考资料】` 的当前轮用户消息组合成 `messages`。系统提示词中明确要求**语气自然连贯、严格依据参考资料、信息不足时适度追问**。
4. **Step D（生成回复）**：调用 `chat_complete` 生成当前轮回答（`max_new_tokens=256`，缓解长解释被截断的问题）。
5. **Step E（记忆沉淀与去污染）**：`self.history` 只追加原始的 `user_input` 和最终的 `reply`，**不把 `【参考资料】` 写入历史**。这样既能保持对话上下文连贯，又不会让每轮检索出的长文本在历史中反复堆积、污染后续轮次。

#### 6. 多轮会话驱动循环（第 6 部分）

* 依次遍历 `conversation_queries`，完整执行每一轮的 `step(query)` 并打印用户输入、改写查询、命中资料和模型回复，方便观察指代消解与检索命中在每一轮的变化。

---

### 二、 运行结果
<img width="1786" height="505" alt="6b855b10-9d1f-4a2c-8b3b-86ca89d4c87e" src="https://github.com/user-attachments/assets/9eec0824-647b-4d28-b9fb-8d2c431f73d6" />
<img width="1779" height="444" alt="ab859776-e1c9-4ebf-8ea9-1f68448d3e41" src="https://github.com/user-attachments/assets/dbe4b06f-20bd-453d-bd45-af0924d47acb" />
<img width="1786" height="630" alt="44673b42-caa1-4978-b434-4631c51d2945" src="https://github.com/user-attachments/assets/c60d6b9f-1dad-4499-9786-83bef030994c" />
<img width="1761" height="139" alt="cfcb6d74-a255-47d9-b28d-b1d0c500ce1e" src="https://github.com/user-attachments/assets/ec043266-46f5-4aeb-b78a-b8d0fff4e4c6" />



---
### 三、 实际使用时的可调参数与扩展点

* **滑动窗口大小（`max_history_turns`）**：默认保留最近 `4` 轮（8 条消息）。对话轮次很多时可调小或进一步升级为“滑动窗口 + 历史摘要压缩”。
* **改写与生成温度（`temperature`）**：改写建议偏低（如 `0.1–0.3`）以保证检索词准确；最终回复可设为 `0.6–0.8` 以兼顾自然表达与事实稳健。
* **生产环境进阶方向**：
* 将 `SimpleKnowledgeBase.search` 替换为真实向量检索 + Rerank，并可增加“是否需要检索”的意图路由（例如对“谢谢解答，再见！”这类寒暄跳过无意义检索）。
* 在 `MultiTurnRAGSession` 中补充结构化会话状态（如用户已确认的偏好/参数），进一步增强长程多轮一致性。
