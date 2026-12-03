Dynamic parameter adjustment.py代码实现了基于“查询长度分档 + 余弦相似度阈值过滤 + 边缘分数扩大召回 + 检索置信度反向调控生成参数与提示词 + 库外拒答 + 简易评测对比”的完整协同流程。

---

### 一、 整体架构与执行顺序

整个程序分为 **Step 0 至 Step 4** 五个阶段，数据流向清晰：

1. **Step 0（初始化与建库）**：检测硬件设备（`cuda` 或 `cpu`）；用 `BAAI/bge-small-zh-v1.5` 对 `data` 编码并开启 `normalize_embeddings=True`，写入 `faiss.IndexFlatIP`（单位向量内积等价于余弦相似度）；加载 `Qwen/Qwen2.5-0.5B-Instruct` 模型与分词器并设为 `eval()` 模式。
2. **Step 1（策略配置与联合决策）**：通过 `DynamicRAGConfig` 集中管理检索深度、相似度阈值、温度与输出预算；`plan_retrieval_and_generation` 结合查询长度与检索得分，输出有效上下文、采样温度、最大生成 Token 数、系统提示词与是否拒答。
3. **Step 2（安全检索与对话模板生成）**：`retrieve_and_generate_dynamic` 执行首轮检索、边缘分数扩大召回、上下文数量截断与拒答分支；`generate_answer` 使用 `tokenizer.apply_chat_template` 构造 `system`/`user` 消息并执行生成。
4. **Step 3（对比评测函数）**：`evaluate_dynamic_cfg` 在 `eval_cases` 上同时测试库内可答问题与库外不可答问题，统计综合得分。
5. **Step 4（运行验证）**：分别测试短查询、长查询、库外问题，并对比 `default_cfg` 与 `strict_cfg` 两组阈值配置的评测得分。

---

### 二、 核心函数与模块逐项解析

#### 1. `DynamicRAGConfig` 与 `plan_retrieval_and_generation`

* **长度决定输出上限**：`len(query) > cfg.long_query_threshold`（默认 `20`）时选用 `long_max_tokens`（`128`），否则选用 `short_max_tokens`（`64`），匹配长短问法的回答篇幅需求。
* **阈值过滤与早退拒答**：遍历 `scores[0]` 与 `indices[0]`，过滤掉无效下标（`idx == -1` 或越界）以及低于 `score_threshold`（默认 `0.45`）的条目。若 `valid_items` 为空，直接返回 `abstained=True` 与 `temperature=0.0`，跳过生成模型以防止无依据编造并节省算力。
* **置信度分档联动生成策略**：
* **高置信度（`top_score >= high_conf_threshold`，默认 `0.65`）**：使用 `high_conf_temp`（`0.5`），系统提示词允许“清晰回答、适度归纳整合，但严禁引入参考资料之外的事实”。
* **中低置信度（`0.45 <= top_score < 0.65`）**：将温度压低至 `mid_conf_temp`（`0.15`），系统提示词切换为强约束（“严格仅使用参考资料中的信息作答；若资料不足以回答，请明确说明资料不足，切勿猜测”）。



#### 2. `retrieve_and_generate_dynamic` 与 `generate_answer`

* **首轮检索与边缘召回兜底**：先按 `short_top_k`（`1`）或 `long_top_k`（`3`）检索，并用 `min(..., len(data), index.ntotal)` 防止越界。若首轮最高分 `top_score_raw` 落在 `[score_threshold - retry_margin, score_threshold)` 区间（如 `0.33 ~ 0.45`），自动扩大到 `max_top_k`（`4`）再检索一次，降低边缘样本误杀概率。
* **最终上下文数量对齐**：在通过阈值过滤的 `valid_items` 中，再按 `short_top_k` 或 `long_top_k` 截取 `kept_items`，既保证相关性达标，又避免短查询拼入过多冗余资料。
* **规范对话模板与安全采样**：`generate_answer` 通过 `tokenizer.apply_chat_template` 拼接 `system` 和 `user` 角色；仅在 `temperature > 0.0` 时启用 `do_sample=True` 并传入 `temperature` 与 `top_p`，最后用 `outputs[0][input_len:]` 精确切片新生成内容。

#### 3. `evaluate_dynamic_cfg` 与 `__main__` 评测逻辑

* **双类样本打分**：库内问题（`should_answer=True`）若未拒答则按 `keywords` 命中比例计分；库外问题（`should_answer=False`）正确触发拒答得 `1.0` 分，否则得 `0.0` 分。
* **阈值对比演示**：末尾对比了默认阈值（`score_threshold=0.45, high_conf_threshold=0.65`）与更严阈值（`score_threshold=0.52, high_conf_threshold=0.68`），直观展示阈值变化对综合表现的影响。

---

### 三、 运行结果
<img width="1325" height="305" alt="492fac6c-cce2-4fa6-b1d7-ba043b704ebd" src="https://github.com/user-attachments/assets/73efc96c-0424-4b5f-bb84-5f20c88ca0bc" />
<img width="1380" height="440" alt="922dc118-c522-4ff0-93e9-fd85a94c5e1e" src="https://github.com/user-attachments/assets/8f4ca274-6a18-4d3a-9f95-4d448af002d7" />
<img width="1084" height="385" alt="537cd036-41f9-4f1a-abff-ccbe97693b59" src="https://github.com/user-attachments/assets/8f77b6af-e91c-4e6f-9695-76cc6d9b49b0" />



---
### 四、 实际使用时的关注点

* **知识库与阈值匹配**：当前 `data` 只有 5 条短句，余弦相似度分值分布较紧凑；接入真实文档切分（Chunk）后，建议先打印一批真实查询的 `top_score` 分布，再校准 `score_threshold`、`retry_margin` 与 `high_conf_threshold`。
* **评测指标扩展**：当前 `evaluate_dynamic_cfg` 侧重关键词覆盖与拒答准确率，属于轻量验证；若用于生产调优，可进一步加入检索召回率（Recall@K）、上下文精确度与答案忠实度评估。
