Generation and Retrieval Parameter Adjustment.py代码实现了一个**可运行、可评测、可调优的中文协同式 RAG（Retrieval-Augmented Generation）原型**。它的核心思路不是把“检索”和“生成”简单串接，而是让**检索置信度（相似度分数与命中结果）动态影响生成策略**，再通过**联合评测函数与网格搜索**反选出一组较优的协同参数。

以下按模块拆解代码的执行逻辑、关键设计细节与可改进之处。

---

### 一、 整体执行流程概览

1. **初始化与建库（第 0 部分）**：加载中文向量模型 `BAAI/bge-small-zh-v1.5` 对知识库做归一化编码，写入 `FAISS` 的 `IndexFlatIP`（内积索引，在单位向量下等价于余弦相似度）；同时加载 `Qwen/Qwen2.5-0.5B-Instruct` 作为生成模型并切换为 `eval()` 模式。
2. **协同策略与动态参数计算（第 1 部分）**：定义 `CollaborativeRAGConfig` 配置类，并根据检索得到的 `scores` 与 `indices` 动态决定上下文过滤、拒答开关、采样温度（`temperature`）与系统提示词严格程度。
3. **协同检索与对话生成（第 2 部分）**：执行首轮检索与“边缘分数扩大召回”兜底，调用 `compute_adaptive_generation_params` 获取联动参数，再用 `tokenizer.apply_chat_template` 构造规范对话输入并生成回答。
4. **联合评测与网格搜索（第 3 部分 & `__main__`）**：在 `eval_dataset` 上遍历 `(top_k, score_threshold, base_temperature)` 参数组合，用加权目标函数选出最优配置并输出测试结果。

---

### 二、 各核心模块详细说明

#### 1. 协同配置与动态参数联动（`CollaborativeRAGConfig` & `compute_adaptive_generation_params`）

* **配置项含义**：
* `top_k` / `max_top_k`：首轮检索数量与扩大召回时的上限数量。
* `score_threshold`：最低余弦相似度阈值，低于该阈值的检索结果会被丢弃。
* `high_conf_threshold`：高置信度分界线，用于区分“匹配度充足”与“匹配度一般”。
* `base_temperature`：基础采样温度，作为动态温度的基准上限。
* `max_new_tokens`：单次生成的最大新 Token 数。


* **三级置信度分流逻辑**：
1. **无有效命中（`valid_pairs` 为空）**：所有候选文档均低于 `score_threshold`，直接返回 `abstained=True`，跳过大模型生成，避免无依据编造并节省推理算力。
2. **高置信度（`top_score >= cfg.high_conf_threshold`）**：将 `adaptive_temp` 限制在 `min(cfg.base_temperature, 0.5)`，提示词允许“清晰回答、适度归纳，但不要引入参考内容之外的事实”。
3. **中低置信度（`score_threshold <= top_score < high_conf_threshold`）**：将温度大幅压低至 `min(cfg.base_temperature * 0.4, 0.2)`，并切换为强约束提示词（“极其严格地仅使用参考内容……若无法直接得出答案，请明确说明参考内容不足”）。



#### 2. 检索兜底与对话模板生成（`collaborative_rag` & `generate_with_chat_template`）

* **边缘分数扩大召回**：当首轮 `top_k` 检索的最高分落在 `[score_threshold - 0.12, score_threshold)` 区间时，代码会用 `max_top_k` 再查一次，尝试补充更多候选再做阈值过滤。
* **安全的采样参数构造**：仅在 `temperature > 0.0` 时开启 `do_sample=True` 并传入 `temperature` 与 `top_p=0.85`，规避部分版本下低温或零温采样参数冲突的问题。
* **精确截取新增 Token**：通过 `input_len = inputs.input_ids.shape[1]` 切片 `outputs[0][input_len:]`，确保解码结果只包含模型新生成的内容，不包含 Prompt 本身。

#### 3. 联合评估与参数寻优（`evaluate_config` & `optimize_joint_parameters`）

* **评测集覆盖两类场景**：
* **库内可答问题**（`should_answer=True`）：综合考量期望文档是否进入 `contexts`（检索侧）以及拒答状态与 `expected_keywords` 覆盖率（生成侧）。
* **库外不可答问题**（`should_answer=False`，如“量子计算如何破解RSA加密？”）：正确触发拒答得 `1.0` 分，未拒答（可能编造）得 `0.0` 分。


* **网格搜索目标函数**：
* 遍历 `top_k`、`score_threshold`、`base_temperature` 共 `3 × 3 × 3 = 27` 组配置。
* 以 `0.7 * joint_score + 0.3 * recall_at_k` 作为综合打分依据，在“整体回答与拒答表现”和“检索召回能力”之间做权衡。



---

### 三、 运行结果
<img width="1445" height="534" alt="625dd04e-f295-45d7-9604-2fc632d583ed" src="https://github.com/user-attachments/assets/a7d3f800-b87e-43e8-bac6-396029f58915" />

---
### 四、 潜在边界与改进建议

* **搜索空间与参数耦合度**：目前网格搜索固定了 `high_conf_threshold=0.65` 和 `0.12` 的兜底窗口，若业务语料整体相似度偏低或偏高，建议把 `high_conf_threshold` 也纳入调优或根据语料分数分布自适应设定。
* **评测指标的局限性**：当前 `sample_score` 使用关键词包含比例作为生成侧近似指标，适合快速跑通闭环；在正式业务中，建议补充**上下文精确度（Context Precision）**、**答案忠实度（Faithfulness）**以及**拒答误杀率**（库内问题被错误拒答的比例）。
* **参数名兼容性**：`AutoModelForCausalLM.from_pretrained(..., dtype=...)` 在较新 `transformers` 版本中推荐使用 `dtype`（部分旧版本参数名为 `torch_dtype`），实际运行环境若版本较老需留意对应参数名。
