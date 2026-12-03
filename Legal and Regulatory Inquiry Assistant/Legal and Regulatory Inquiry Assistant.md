Legal and Regulatory Inquiry Assistant.py代码实现了一个**端到端的中文法律检索增强生成（RAG）原型系统**。整体流程涵盖：**数据清洗 → 文本向量化与 FAISS 索引 → 向量检索与大模型生成**，选用轻量级中文向量模型（`bge-small-zh-v1.5`）与指令微调模型（`Qwen2.5-1.5B-Instruct`）以便在普通硬件上运行。

---

### 一、 核心架构与工作流

```text
原始法规 DataFrame ─▶ [1. 数据清洗] ─▶ cleaned_text 列表
                                             │
                                             ▼
用户提问 (Query) ─▶ [2. 向量化 (BGE)] ─▶ [3. FAISS 检索 Top-K] ─▶ 拼接 Context
                                                                        │
                                                                        ▼
                        最终回答 ◀─ [5. 截取新 Token 并解码] ◀─ [4. Qwen2.5 生成]

```

---

### 二、 分模块详细解析

#### 0. 计算设备自动检测

* 通过 `torch.cuda.is_available()` 判断是否有可用 GPU，自动选择 `"cuda"` 或 `"cpu"`，供向量模型加载与推理使用。

#### 1. 数据清洗与标准化模块（`clean_and_standardize_law_data`）

负责将原始表格数据规整为可向量化的干净文本：

* **去重**：`df.drop_duplicates().copy()` 避免重复法条污染索引，并使用 `.copy()` 规避 pandas 视图修改警告。
* **缺失值过滤**：`df.dropna(subset=['title', 'regulation_text']).reset_index(drop=True)` 剔除标题或正文为空的记录，并重建连续索引，保证行号与后续列表索引一致。
* **空白符归一化**：`re.sub(r'\s+', ' ', str(x)).strip()` 将换行、制表符、连续空格压缩为单个空格并去除首尾空白。

#### 2. 中文向量化与 FAISS 索引构建模块

* **`ChineseLegalVectorizer`**：
* 加载 `BAAI/bge-small-zh-v1.5` 分词器与编码器，并调用 `.eval()` 关闭 Dropout 等训练层行为。
* `encode()` 遍历文本列表，截断/填充至最大长度 `512`，在 `torch.no_grad()` 下提取 `[CLS]` 位置（索引 `0`）的隐藏状态作为句向量。
* 最终统一转换为 `np.float32` 类型的二维数组 `(N, Dim)`，满足 FAISS 的输入类型与维度要求。


* **`LegalFaissIndex`**：
* 封装 `faiss.IndexFlatL2(dim)`，基于 **L2 欧氏距离**计算向量相似度（距离越小越相似）。
* `add_vectors()` 校验输入必须为二维矩阵后再写入索引；`search()` 返回 `distances` 和 `indices` 两个二维数组，形状均为 `(num_queries, k)`。



#### 3. 中文 RAG 法律问答生成模块（`ChineseLegalRAGSystem`）

将检索结果注入提示词并驱动生成模型输出：

1. **查询编码与检索**：将 `query` 编码为向量后调用 `faiss_index.search(query_vec, k=1)` 取出最相关的一条法条作为 `context`。
2. **对话模板构造**：采用 `system` + `user` 消息结构，显式约束模型“严格根据参考背景知识回答”“未提及则明确回答不知道”，降低幻觉风险。
3. **Chat Template 格式化**：使用 `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` 将消息转换为 Qwen2.5 期望的对话格式字符串。
4. **受控生成与 Token 裁剪**：
* 设置 `max_new_tokens=150`、`temperature=0.3`、`do_sample=True`，在保留一定采样灵活性的同时降低发散度。
* `generated_ids` 包含输入 Prompt 与新生成内容，通过切片 `output_ids[len(input_ids):]` 剥离输入部分，再解码为纯文本回答。



#### 4. 主程序测试流程

构造了《民法典》第 123 条与《刑法》第 264 条两条模拟数据，串行执行清洗、建库、检索与问答，并打印查询词、命中的背景知识与模型输出。
<img width="530" height="398" alt="cbeeff6c-d0d8-4f48-926f-25dba4f0c854" src="https://github.com/user-attachments/assets/72ddf652-417e-4d34-9582-add0dbc1e853" />

---

### 三、 潜在问题与工程改进建议

1. **默认维度参数不一致（隐患）**：`LegalFaissIndex.__init__` 默认 `dim=512`，而 `BAAI/bge-small-zh-v1.5` 的实际向量维度为 `512`（主程序中传入了 `vectors.shape[1]` 得以对齐，但若更换为 `768` 或 `1024` 维模型，默认值会造成误导）。建议将 `dim` 设为必填参数或从向量维度显式传入。
2. **向量池化与归一化细节**：BGE 系列模型通常推荐对 `[CLS]` 向量做 **L2 归一化**，若改用余弦相似度（`IndexFlatIP` + 向量归一化），对语义长度不一的法条往往更稳健；此外逐条 `for` 循环编码在法条较多时吞吐较低，可改为批量（batch）编码。
3. **长法条分块与元数据丢失**：真实法律法规单条可能超过 `512` token，直接截断会丢失后半段；同时 `law_articles` 只保留了 `cleaned_text`，丢弃了 `title`（如“民法典第123条”），检索结果拼接时建议带上法条标题以增强溯源。
4. **检索结果越界判断**：FAISS 在索引为空或未找到有效近邻时可能返回 `-1`，当前 `if idx < len(self.documents):` 建议改为 `if 0 <= idx < len(self.documents):` 更安全。
