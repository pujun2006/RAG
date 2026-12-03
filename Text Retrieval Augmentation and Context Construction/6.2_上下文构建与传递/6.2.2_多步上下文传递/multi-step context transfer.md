multi-step context transfer.py通过将“**查询改写 $\rightarrow$ 增量检索与去重 $\rightarrow$ 证据与历史状态更新 $\rightarrow$ 上下文聚合生成**”封装进一个迭代循环，把原先静态的“单次检索 + 问答拼接”升级为了动态演进的多步 RAG 闭环。

以下是该代码的逐模块结构拆解与数据流转机制说明：

---

### 一、 总体数据流转架构

```
  [初始问题 q_1] ──► (1) 检索 & 过滤 ──► [新增文档片段]
                                              │
  ┌─────────◄ 写入历史状态 ◄── (3) 生成回答 ◄──┴──► [累计证据池 + 历史问答]
  │                                                      ▲
  └──► [新问题 q_2 + 上轮回答 ans_1] ──► (2) 再检索 & 去重 ┘

```

在每一轮循环（`step = 1, 2, 3`）中，系统同时维护两条不断演进的上下文轨道：**外部知识证据轨道**（`collected_evidences`）和**内部推理对话轨道**（`qa_history`）。

---

### 二、 核心模块逐段解析

#### 1. 模型外置初始化与编码封装（性能优化）

```python
embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name).to(device)
embed_model.eval()

```

* **解决的问题：** 原代码在 `generate_embeddings()` 内部加载权重，多步调用时会重复读盘与搬运显存。外置到全局后，模型只加载一次。
* **推理模式与掩码池化：** `embed_model.eval()` 关闭 Dropout 等训练层；`generate_embeddings()` 内部结合 `attention_mask` 做加权平均（Mean Pooling），排除批处理补零（Padding）对句向量的稀释，保证短句与长句的语义向量处于同一尺度。

#### 2. 增量检索与已读去重（`retrieve_top_k`）

```python
def retrieve_top_k(query_text, doc_texts, doc_embeddings, seen_indices, top_k=2):
    q_emb = generate_embeddings([query_text])[0]
    scores = cosine_similarity([q_emb], doc_embeddings)[0]
    ranked_indices = np.argsort(scores)[::-1]

    selected = []
    for idx in ranked_indices:
        if int(idx) not in seen_indices:
            selected.append(int(idx))
            seen_indices.add(int(idx))
        if len(selected) >= top_k:
            break
    return [doc_texts[i] for i in selected]

```

* **全量降序排序：** `np.argsort(scores)[::-1]` 将所有知识库切片按余弦相似度从高到低排列。
* **状态集合 `seen_indices`：** 用集合记录历次已召回文档的索引。遍历排序结果时跳过已收录索引，确保每一步召回的都是**增量新证据**，避免同一批高分文档在多轮循环中被反复塞进提示词，浪费上下文窗口。

#### 3. 步间上下文感知的查询改写（`search_query`）

```python
search_query = f"{q} {qa_history[-1]['ans']}" if qa_history else q

```

* **第 1 步（`qa_history` 为空）：** 直接使用初始问题 `q` 检索基础背景知识。
* **第 2 步及以后：** 将当前子问题 `q` 与上一轮生成的中间结论 `qa_history[-1]['ans']` 拼接成新的检索查询。
* **连贯性作用：** 让检索器“知道上一轮已经回答了什么”，从而把语义重心偏移到前文引出的新概念或未覆盖的细节上，实现跨步的信息补全（当知识库中所有相关文档都被召回后，`new_docs` 会自然返回空列表，不会重复堆砌）。

#### 4. 双轨状态积累与结构化 Prompt 组装

```python
collected_evidences.extend(new_docs)
...
qa_history.append({"q": q, "ans": ans})

```

代码没有使用无结构的字符串 `+=` 拼接，而是拆分为两个结构化列表并在每步重新格式化渲染：

* **累计参考证据（`evidence_block`）：** 按召回顺序汇聚历次筛选出的客观依据，约束模型言之有据，防止在多轮推演中偏离原始事实。
* **历史问答（`history_block`）：** 完整保留先前的提问与中间回答，使模型在处理第 2 步的指代关系或第 3 步的全局总结时，能够直接承接前文的术语体系与逻辑脉络。

#### 5. 确定性生成与增量切片截取

```python
output = generator(prompt, max_new_tokens=120, do_sample=False)
ans = output[0]["generated_text"][len(prompt) :].strip()

```

* **`do_sample=False`：** 采用贪心解码（Greedy Decoding），消除随机采样带来的波动，让多步之间的表述风格与结论更加稳定。
* **`[len(prompt) :]`：** Hugging Face `text-generation` 管道默认返回“输入提示词 + 新生成文本”，通过按字符长度切片只提取模型新增的回答存入 `qa_history`，防止 Prompt 自身被嵌套进下一轮的历史记录中。

---

### 三、 运行结果
<img width="1776" height="515" alt="f59805fc-3086-4f46-a13d-387163a9df5c" src="https://github.com/user-attachments/assets/c3623993-922a-4c74-935e-5ba49597cb7a" />

---
### 四、 生产环境进阶扩展方向

该示例为了便于运行做了最小化实现（4 条内存文本 + 3 轮固定问题）；若要迁移到真实业务场景，通常还会在此骨架上叠加三项能力：

| 扩展环节 | 精简示例的做法 | 生产环境改进方案 |
| --- | --- | --- |
| **查询改写** | 简单字符串拼接 `f"{q} {last_ans}"` | 让 LLM 专门提炼“信息缺口”并输出精简检索词，避免长回答引入无关词干扰向量相似度 |
| **记忆容量控制** | `collected_evidences` 与 `qa_history` 持续累加 | 设定最大窗口阈值，对早期轮次的问答做**增量摘要压缩**，或引入 Reranker 精排保留 Top-K 核心证据 |
| **循环终止条件** | 固定遍历 3 个预设 `queries` | 增加自检判断（如证据已充分、连续两轮无新文档召回或达到最大步数上限时提前终止） |
