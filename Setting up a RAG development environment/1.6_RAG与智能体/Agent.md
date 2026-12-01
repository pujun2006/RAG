Agent.py代码实现了一个最小可运行的 **Agentic RAG（智能体驱动的检索增强生成）** 原型。整体结构采用分层解耦设计，把“向量检索”、“文本生成”和“智能体决策循环”拆分为三个独立类，最后在 `__main__` 入口中串联执行。

---

### 一、 向量检索层：`VectorRetriever`

负责把非结构化文本转化为数学向量，并根据相似度找出最相关的知识片段。

* **初始化与建库（`__init__`）**：
* 接收原始文档列表 `documents` 并保存在 `self.documents` 中。
* 调用 `TfidfVectorizer().fit_transform(documents)` 统计词频与逆文档频率（TF-IDF），生成文档向量矩阵 `self.doc_vectors`。在真实生产环境中，这一步通常对应离线阶段使用神经网络嵌入模型（Embedding Model）编码文本并存入 FAISS 或专用向量数据库。


* **在线相似度召回（`search`）**：
* `self.vectorizer.transform([query])`：用同一套词表与权重规则把用户查询句转化为向量。
* `cosine_similarity(query_vec, self.doc_vectors)[0]`：计算查询向量与库内所有文档向量的余弦相似度，得分越接近 `1` 表示方向越一致、相关性越高。
* `np.argsort(scores)[::-1][:top_k]`：对相似度得分从高到低排序，截取前 `top_k` 条结果的索引，返回包含 `doc_id`（文档编号，便于后续去重）、`score`（相关度得分）和 `content`（原文内容）的字典列表。



---

### 二、 生成层：`AnswerGenerator`

负责接收筛选后的参考依据，将零散证据组织成面向用户的最终回答。

* **空结果兜底**：如果 `contexts` 为空，直接返回“未检索到相关内容”的提示，防止模型在缺乏依据时凭空编造。
* **证据汇总输出（`generate`）**：
* 将检索出的多条文本块拼接为参考依据列表。
* 在实际应用中，这里会把 `question` 和 `contexts` 组装成系统提示词（Prompt），喂给 `GPT2LMHeadModel` 或指令微调大模型进行阅读理解与自然语言生成；本示例用格式化字符串模拟了“严格依据检索结果作答”的输出边界。



---

### 三、 智能体控制层：`RagAgent`

这是整个示例中体现“智能体”自主性的核心，它不把用户问题直接丢给检索器，而是增加了**规划、观察、反思与状态记忆**。

* **状态与短期记忆（`self.memory`）**：在 `__init__` 中初始化空列表，用于记录每一次子查询的执行情况与命中条数，形成可追踪的推理轨迹。
* **任务规划与查询拆解（`plan_subqueries`）**：
* 针对复合型问题（例如示例中的 `"RAG 和智能体在系统中的分工是什么？"`），检测到 `"和"`、`"与"`、`"对比"` 等连接词时，把原问题拆分为多个独立子查询。
* 这样做的目的是避免单次向量检索因为句子过长或包含多个主题而导致语义稀释、漏召回某一方的资料。


* **“感知—行动—观察—反思”执行循环（`run`）**：
1. **多步取证**：遍历 `subqueries`，逐个调用 `self.retriever.search(...)` 工具获取候选文档，并用 `min_score` 阈值过滤掉低相关噪声。
2. **自我反思与查询改写（Fallback）**：如果某次子查询没有命中任何有效文档（`not valid_hits`），Agent 不会直接放弃，而是触发一次简单的查询改写（去掉 `"是什么"`、`"怎么"` 等疑问停用词）再次检索，模拟 Agent 的纠错重试机制。
3. **证据去重合并**：使用字典 `collected_docs: dict[int, str]` 以 `doc_id` 为键保存命中的文档，确保不同子查询召回同一条文档时不会重复塞入上下文。
4. **汇总交付**：所有子查询执行完毕后，把去重后的证据列表交给 `self.generator.generate(...)` 生成最终回答。



---

### 四、 主程序执行流程（`__main__`）

1. **构建知识库**：定义包含 4 条短文本的 `kb_docs`，模拟企业内部文档切片（Chunks）。
2. **组装组件**：依次实例化检索器 `retriever`、生成器 `generator`，并将两者作为工具注入 `agent`。
3. **运行与可观测性输出**：
* 调用 `agent.run("RAG 和智能体在系统中的分工是什么？")` 时，Agent 先把问题拆成 `"RAG"` 和 `"智能体在系统中的分工是什么？"` 两部分分别检索，召回对应文档并去重。
* 最后打印完整回答以及 `agent.memory` 中的执行轨迹，便于开发者排查每一步检索是否命中预期。



---

### 五、 运行结果
<img width="1181" height="185" alt="042810b8-7f64-4b5b-95fd-7ab10cd4a2a4" src="https://github.com/user-attachments/assets/990bf945-149c-4ac3-96fc-5a83705ccd20" />

---
### 六、 工程落地时的替换升级点

* **中文分词优化**：`scikit-learn` 默认的 `TfidfVectorizer` 按空格和标点切词，直接处理连续中文句子效果有限；若继续使用 TF-IDF 处理中文，通常需配合 `jieba` 分词或字符级 `analyzer="char"`，而在现代 RAG 中则会直接替换为支持中文的稠密向量模型（Dense Embedding）。
* **决策模型升级**：示例中的 `plan_subqueries` 和改写逻辑由硬编码规则实现；在完整 Agent 架构中，这一层通常由支持 Function Calling / Tool Use 的大语言模型承担，由模型自主判断是否需要检索、如何改写查询词以及何时停止循环。

[Document Similarity Search in NLP with Python Code](https://www.youtube.com/watch?v=JfMEUkCNfsc)
This video walks through how TF-IDF vectorization and cosine similarity work together in Python to measure document similarity, which is the exact retrieval mechanism used in `VectorRetriever` above.
