Context_matching.py代码实现了一个完整的端到端 **RAG（检索增强生成）** 原型：先用句向量模型将健康知识文本编码并存入 **FAISS**，再根据用户提问检索出最相关的 Top-2 文档片段，最后把这些片段拼成背景信息喂给 **Qwen2.5-0.5B-Instruct** 生成回答。

相比前几段只关注“向量距离/索引”的片段，这段代码把**真实文本映射、向量检索、Prompt 拼装与大模型推理生成**串成了一条可运行的闭环。

---

### 一、 环境配置与数据准备（Step 1）

```python
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 镜像加速

```

* 在导入 `sentence_transformers` / `transformers` 之前设置 `HF_ENDPOINT`，可让 Hugging Face 模型权重与分词器优先走国内镜像下载，减少网络超时或下载失败。

```python
documents = [
    "糖尿病患者饮食应以高纤维、低升糖指数（GI）食物为主，如粗粮和蔬菜。",
    "定期监测血糖并保持适量运动是管理二型糖尿病的关键措施。",
    "高血压患者需要控制钠盐摄入，每天建议不超过 5 克。",
    "合理的少食多餐策略有助于糖尿病患者平稳餐后血糖波动。"
]

query_text = "如何管理糖尿病的饮食？"

```

* `documents` 是迷你知识库（4 条中文健康建议，其中第 0、3 条直接讲糖尿病饮食，第 1 条讲血糖监测与运动，第 2 条是高血压干扰项）。
* `query_text` 是用户的具体提问。

---

### 二、 Embedding 向量化与 FAISS 建库（Step 2）

```python
embed_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embed_model = SentenceTransformer(embed_model_name)

doc_embeddings = embed_model.encode(documents, normalize_embeddings=True).astype("float32")
dimension = doc_embeddings.shape[1]  # 自动获取向量真实维度 (384维)

index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)

```

* **专用句向量模型**：选用多语言 `MiniLM-L12-v2`，把整段中文句子映射为 **384 维**稠密向量。
* **`normalize_embeddings=True`**：对每个向量做 **L2 归一化**（模长变为 1）。当两个单位向量做归一化后，欧氏距离的平方 $\Vert{}u - v\Vert{}_2^2 = 2 - 2\langle u, v\rangle$ 与余弦相似度 $\langle u, v\rangle$ 存在严格单调对应关系，因此用 `IndexFlatL2` 也能很好地反映语义远近。
* **`.astype("float32")` 与 `IndexFlatL2**`：满足 FAISS 对单精度浮点数组的要求；由于这里只有 4 条文档，使用精确暴力索引 `IndexFlatL2` 既简单又不会有近似桶划分误差。

---

### 三、 加载生成大模型（Step 3）

```python
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
gen_model = AutoModelForCausalLM.from_pretrained(gen_model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
gen_model.to(device)

```

* 加载轻量级指令微调模型 `Qwen/Qwen2.5-0.5B-Instruct`（约 0.5B 参数，适合在单机 CPU 或小显存 GPU 上快速跑通演示）。
* 自动检测 `cuda` 是否可用，决定在 GPU 还是 CPU 上运行生成推理。

---

### 四、 检索与生成核心函数（Step 4）

#### 1. 查询向量化与上下文召回

```python
def get_query_embedding(text):
    embedding = embed_model.encode([text], normalize_embeddings=True).astype("float32")
    return embedding


def retrieve_context(query_embedding, top_k=2):
    distances, indices = index.search(query_embedding, top_k)
    retrieved_docs = [documents[idx] for idx in indices[0]]
    return retrieved_docs

```

* `get_query_embedding` 同样开启 `normalize_embeddings=True` 并转为 `float32`，保证与建库向量的空间与尺度一致。
* `retrieve_context` 调用 `index.search(..., top_k=2)` 拿到最相近的两个下标 `indices[0]`，再反查 `documents` 取出原始中文文本（而不是只返回冷冰冰的数字 ID）。

#### 2. 构造对话 Prompt 与生成回答

```python
def generate_answer(query, context_list):
    context_str = "\n".join([f"- {doc}" for doc in context_list])

    messages = [
        {"role": "system", "content": "你是一个专业的健康助手，请根据背景信息准确回答用户问题。"},
        {"role": "user", "content": f"【背景信息】\n{context_str}\n\n【用户问题】\n{query}"}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

```

* 把 `context_list` 格式化为分点列表放入 `【背景信息】`，再附带 `【用户问题】`。
* `tokenizer.apply_chat_template(..., add_generation_prompt=True)` 会按 Qwen2.5 的对话模板拼接特殊标记，并在末尾加上引导模型开始回复的提示符。

```python
    with torch.no_grad():
        outputs = gen_model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.3,
            do_sample=True
        )

    new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return answer.strip()

```

* `torch.no_grad()` 关闭梯度计算以节省显存/内存并加速推理。
* `max_new_tokens=100` 限制最多新生成 100 个 token；`temperature=0.3` 配合 `do_sample=True` 让输出偏向稳健、贴合参考文本，同时保留轻微自然表达。
* **切片截取新 Token**：`model.generate` 返回的 `outputs[0]` 包含“输入 prompt + 新生成内容”，通过 `inputs["input_ids"].shape[-1]:` 裁掉输入部分，只解码真正新生成的回复。

---

### 五、 执行流程与实际工程注意点

Step 5 依次执行 `get_query_embedding` → `retrieve_context(top_k=2)` → `generate_answer`，针对 `"如何管理糖尿病的饮食？"`，正常情况下会优先命中第 0 条（高纤维、低 GI、粗粮蔬菜）和第 3 条（少食多餐、平稳餐后血糖），并由 Qwen2.5 整合生成回答。

| 环节 / 细节 | 当前脚本做法 | 实际落地时的改进方向 |
| --- | --- | --- |
| **边界与异常防护** | 直接用 `indices[0]` 索引 `documents` | 当索引为空或异常返回 `-1` 时应加保护判断，避免 `IndexError` 或取到 `documents[-1]` |
| **提示词约束** | 要求“根据背景信息准确回答” | 若希望严格防编造，可补充“若背景信息不足，请明确说明无法确定，不要自行推测” |
| **知识库规模与切分** | 4 条短句整句向量化、全量 `IndexFlatL2` | 文档变长需先分块（Chunking）；数据量增大后需改用 IVF/HNSW 等 ANN 索引及持久化保存 |
| **生成模型能力** | `0.5B` 小模型推理快但复杂推理有限 | 业务要求较高时，可替换为更大参数量的指令模型或接入 API |

---
### 六、 运行结果
<img width="1775" height="234" alt="a41b2b3c-8754-418a-8c4c-723e2b9de8d2" src="https://github.com/user-attachments/assets/96774cff-267c-405f-9958-009c4d65e78f" />
