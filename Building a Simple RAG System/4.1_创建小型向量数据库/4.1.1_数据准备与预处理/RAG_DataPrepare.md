RAG_DataPrepare.py代码实现了 RAG 流程中的**离线数据准备、文本清洗、稠密向量（Dense Embedding）批量生成与安全持久化**。它把原始医疗健康短文本整理成结构化表格，编码为归一化语义向量，并存入 Pickle 文件以供后续检索模块复用。

---

### 核心流程与模块拆解

#### 1. 环境镜像与数据加载（Step 1）

* 设置 `os.environ["HF_ENDPOINT"] = "[https://hf-mirror.com](https://hf-mirror.com)"`，在加载 Hugging Face 模型前配置国内镜像源。
* 使用 `pandas.DataFrame` 组织带有 `document_id` 与 `text` 的 5 条中文医疗健康文本，体现了预处理阶段“保留文档标识与原始字段”的规范。

#### 2. 文本清洗与规范化（Step 2）

`clean_text` 函数依次完成三项处理：

* `text.lower()`：统一英文字母大小写，减少大小写变体带来的词元分裂。
* `re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\s]", "", text)`：仅保留英文字母、数字、常见中文字符（`\u4e00-\u9fff`）与空白符，剔除其他符号。
* `re.sub(r"\s+", " ", text).strip()`：合并连续空白为单个空格并去除首尾空白。

> **一个值得注意的细节**：这条正则把中英文逗号、句号等标点也一并删掉了。在通用检索中影响有限，但在长文本分块或强依赖标点断句、专有名词符号（如型号、化学式、特殊符号）的场景下，过度清洗可能丢失断句或语义线索。

#### 3. 稠密向量模型加载与批量编码（Step 3 & Step 4）

* **模型选型**：使用 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`，支持多语言语义表征，体积相对轻量。代码注释也点明了关键实践：Transformer 类嵌入模型直接输入自然文本即可，不需要像传统词袋/TF-IDF 那样预先做空格分词。
* **批量处理与归一化**：
* 将 `df['clean_text'].tolist()` 一次性传入 `model.encode(...)`，设置 `batch_size=32`，比逐条编码更能发挥向量化计算吞吐。
* `normalize_embeddings=True` 将每条向量归一化为单位长度。归一化后，向量点积（内积）即等价于余弦相似度，检索时无需再单独做模长除法。


* `df['embedding'] = list(embeddings)` 把形状为 `(N, D)` 的二维数组按行拆分为 `N` 个一维 `ndarray` 存入列中，方便按行对齐文档元数据。

#### 4. 持久化存储与回读校验（Step 5）

* **为什么不用 CSV 直接存向量**：CSV 本质是文本格式，直接写入 NumPy 数组会导致数组结构被截断或转成难以直接计算的纯字符串；即使转成 JSON/列表字符串，读写开销和体积也远不如二进制格式。
* **Pickle 持久化与校验**：`df.to_pickle(...)` 完整保留了 DataFrame 列类型与单元格内 `np.ndarray` 的数据类型与维度；随后通过 `pd.read_pickle(...)` 回读并检查 `type(first_vector)` 与 `first_vector.shape`，确保离线产物可用。

#### 5. 运行结果
<img width="699" height="245" alt="36c38324-6d2a-43d9-b6f9-8c08e88821d9" src="https://github.com/user-attachments/assets/8852d88b-b54a-4332-a777-2d201cd76b80" />
