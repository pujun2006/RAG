Context Optimization.py把原本单纯的“Top-N 相关性排序”升级为“相关性阈值门控 + 最大边际相关性（MMR）贪心筛选 + 语义冗余惩罚”**的上下文优化流水线。它不再只看单条文本与查询有多像，而是同时衡量**“它对回答问题有多大帮助”**与**“它和已经选进来的内容有多重复”。

---

### 一、 总体处理流程

```
[查询向量 + 文档向量库]
       │
       ▼ (1) 最低相关性阈值过滤 (min_score) ──► 剔除低相关噪声
[合格候选池 candidate_indices]
       │
       ▼ (2) MMR 迭代贪心筛选 (while 循环)
       ├── 第 1 轮：selected 为空，redundancy = 0 ──► 选中与查询最相关的文档
       ├── 第 2 轮：计算候选与第 1 条的相似度惩罚 ──► 选中“既相关又具新意”的文档
       └── 第 k 轮：持续权衡相关度与最大相似度惩罚 ──► 凑满 top_k 条非冗余上下文

```

---

### 二、 核心模块逐段解析

#### 1. 嵌入模型全局常驻与掩码池化

```python
embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name).to(device)
embed_model.eval()

```

* **避免重复初始化：** 将分词器与编码模型放在函数外部加载一次，后续批量编码候选文本与查询时直接复用内存/显存中的模型。
* **Mean Pooling 掩码加权：** `generate_embeddings()` 内部利用 `attention_mask` 过滤掉补零（Padding）位置，只对真实 Token 的隐藏状态求平均，确保短句与长句的余弦相似度计算不受长度补齐的失真影响。

#### 2. 相关性阈值门控（`min_score`）

```python
query_sims = cosine_similarity([query_emb], doc_embs)[0]
candidate_indices = [
    i for i, score in enumerate(query_sims) if score >= min_score
]

```

* **作用：** 在进入多样性筛选前，先剔除与 `query` 余弦相似度低于 `min_score`（示例中设为 `0.5`）的噪声文本。
* **必要性：** 如果不做阈值截断，MMR 为了追求“与已选文本差异最大”，在候选池较小时可能会把完全跑题的低分文档当成“高多样性”结果选进来。

#### 3. 最大边际相关性（MMR）核心公式与贪心迭代

`mmr_optimize_context()` 实现了经典的 MMR 评分准则：

$$\text{MMR}(d_i) = \lambda \cdot \text{Sim}(d_i, q) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j)$$

代码中的对应实现如下：

```python
for idx in candidate_indices:
    relevance = query_sims[idx]
    if not selected_indices:
        redundancy = 0.0
    else:
        sim_to_selected = cosine_similarity(
            [doc_embs[idx]], doc_embs[selected_indices]
        )[0]
        redundancy = float(np.max(sim_to_selected))

    mmr_score = lambda_param * relevance - (1 - lambda_param) * redundancy

```

这段逻辑分两步工作：

* **首条锚定（`selected_indices` 为空时）：** 此时 `redundancy = 0.0`，公式退化为 $\lambda \cdot \text{Sim}(d_i, q)$，因此第 1 条选中的必然是与查询最相关的核心文本，保证回答不偏题。
* **后续惩罚筛选（`selected_indices` 非空时）：**
* `relevance` 衡量候选文档与用户问题的贴合度。
* `np.max(sim_to_selected)` 找出候选文档与**已选集合中任意一条文档的最大相似度**，作为语义冗余惩罚项。只要某条候选文本和已入选的任意一句话意思高度雷同，它的惩罚项就会很高，总分随之下降。
* 每轮循环挑出当前 `mmr_score` 最高的文档加入 `selected_indices`，并从 `candidate_indices` 中移除，直到凑满 `top_k` 条或候选池耗尽。



#### 4. 关键超参数 `lambda_param` 的调节机制

代码中的 `lambda_param=0.65` 控制相关性与去冗余之间的权重分配：

| `lambda_param` 取值 | 行为特征 | 适用场景 |
| --- | --- | --- |
| **`1.0`** | 退化为纯余弦相似度 Top-K 排序，完全不考虑重复度 | 仅需单一最匹配事实的简单问答 |
| **`0.6 ~ 0.75`** | 优先保证紧扣问题，同时过滤高度同义的复述句子 | 常规知识库问答、技术文档检索（示例采用的区间） |
| **`0.3 ~ 0.5`** | 强力抑制相似内容，尽可能覆盖不同维度或补充视角 | 多角度综述、复杂问题拆解与跨段落汇总 |

#### 5. 结构化上下文拼接与确定性生成

```python
contextual_text = "\n".join(f"- {t}" for t in optimized_texts)
...
result = generator(formatted_input, max_new_tokens=150, do_sample=False)

```

* **列表条目隔离：** 用 `- ` 将筛选后的非冗余语句逐条列出，帮助生成模型清晰区分不同维度的论据，而不是把多句话混成一团。
* **贪心解码（`do_sample=False`）：** 固定生成采样策略，便于在调整 `lambda_param` 或 `min_score` 时稳定观察上下文变化对最终回答质量的直接影响。
---
#### 6. 运行结果
<img width="1631" height="455" alt="2fc47767-0363-4969-90c0-e2ed003dbee1" src="https://github.com/user-attachments/assets/cb847995-d17d-4b30-aaae-0942d39917c4" />
