RAG_EmbeddedGeneration_Storage.py代码实现了一个完整的**文本向量化（Text Embedding）与持久化存储流水线**。它的核心作用是读取预处理后的文本数据，使用多语言句向量模型将文本转化为稠密向量，并将纯向量和“文本+向量”合并后的表格分别保存为 `.pkl` 文件，最后进行读取验证。

---

### 一、 整体流程与核心设计

1. **网络与容错准备**：设置 Hugging Face 镜像源，检查输入文件是否存在（不存在则生成模拟数据），并清洗空值（`NaN`），保证流水线不会因缺文件或脏数据中断。
2. **模型加载与批处理编码**：加载支持多语言（含中文）的轻量级 Sentence-BERT 模型，通过 `batch_size` 批量推理提升计算吞吐量，并对向量做 L2 归一化。
3. **双路持久化（Pickle）**：
* `text_embeddings.pkl`：仅保存向量矩阵（适合直接送入向量检索、聚类或深度学习训练）。
* `text_data_with_embeddings.pkl`：将向量列挂载回 `DataFrame`（适合保留 `document_id`、原文等元数据做业务对齐或调试）。


4. **回读校验**：重新加载两个 `.pkl` 文件，检查类型、维度与单条样本提取是否正常。

---

### 二、 分步详细解析

#### 0. 导入依赖与镜像配置

```python
import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

```

* **`os.environ["HF_ENDPOINT"] = "[https://hf-mirror.com](https://hf-mirror.com)"`**：必须在导入或实例化 `SentenceTransformer` 之前设置，使 `huggingface_hub` 默认走镜像站下载模型权重，避免直连超时。
* **`pickle` 与 `pandas.to_pickle**`：相比 CSV，Pickle 能完整保留 NumPy 数组精度、数据类型与嵌套结构，不会把向量序列化成难以解析的字符串。

#### Step 1：加载预处理数据与容错清洗

```python
input_file = "preprocessed_data_with_embeddings.pkl"

if not os.path.exists(input_file):
    df = pd.DataFrame({
        'document_id': [1, 2, 3],
        'clean_text': [
            "糖尿病是一种慢性疾病，需要长期的血糖控制。",
            "高血压患者应注意饮食，避免摄入过多盐分。",
            "心脏病的发病原因与生活方式有密切关系。"
        ]
    })
else:
    df = pd.read_pickle(input_file)

df['clean_text'] = df['clean_text'].fillna('')

```

* **文件兜底**：若本地没有上游生成的 `preprocessed_data_with_embeddings.pkl`，自动构造 3 条医疗相关中文样例数据，方便独立运行测试。
* **空值处理**：`fillna('')` 防止 `NaN` 传入编码器导致类型错误或异常。

#### Step 2：初始化嵌入模型

```python
embedding_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = SentenceTransformer(embedding_model_name)

```

* **`paraphrase-multilingual-MiniLM-L12-v2`**：基于 MiniLM 的多语言句向量模型（支持包括中文在内的 50+ 种语言），输出向量维度通常为 **384 维**，体积小、推理快，适合语义相似度检索、聚类与分类基线。
* 若本机有可用 GPU，PyTorch 通常会自动选择 CUDA；也可显式传入 `device="cuda"` 或 `device="cpu"` 控制运行设备。

#### Step 3：批量生成嵌入向量

```python
embeddings = embedding_model.encode(
    df['clean_text'].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True
)

```

* **批量推理**：将 `Series` 转为 Python `list` 后一次性传入 `.encode()`，由模型内部按 `batch_size=32` 分批并行计算，比 `df['clean_text'].apply(...)` 逐行调用快得多。
* **`normalize_embeddings=True`**：将每个向量归一化为单位长度（L2 范数为 1）。归一化后，**两个向量的点积（dot product）就等价于余弦相似度**，后续检索或计算相似度更快。

#### Step 4 & Step 5：保存独立向量与合并数据集

```python
# Step 4: 纯向量
output_embeddings_pkl = "text_embeddings.pkl"
with open(output_embeddings_pkl, "wb") as f:
    pickle.dump(embeddings, f)

# Step 5: 原始数据 + 向量
df['embedding_vector'] = list(embeddings)
output_combined_pkl = "text_data_with_embeddings.pkl"
df.to_pickle(output_combined_pkl)

```

* **`list(embeddings)`**：`embeddings` 一般是形状为 `(N, D)` 的二维 `np.ndarray`（`N` 为文本条数，`D` 为向量维度）。`list(embeddings)` 会将其拆成长度为 `N` 的列表，每个元素是一个一维向量（`np.ndarray`），这样才能作为单列赋值给 `df['embedding_vector']`。

#### Step 6：读取验证

```python
with open(output_embeddings_pkl, "rb") as f:
    loaded_embeddings = pickle.load(f)
print(f"-> [纯向量 pkl 验证] 成功加载，数据类型: {type(loaded_embeddings)}, 形状/数量: {np.array(loaded_embeddings).shape}")

loaded_df = pd.read_pickle(output_combined_pkl)
first_vec = loaded_df.iloc[0]['embedding_vector']
print(f"-> [结合数据 pkl 验证] 提取第 1 条向量成功，数据类型: {type(first_vec)}, 维度: {len(first_vec)}")

```

* 分别验证了独立向量文件和 `DataFrame` 文件的可读性、维度一致性以及单行向量的提取方式。

---

### 三、 运行结果
<img width="1430" height="568" alt="5225df35-cf78-442b-b769-0a94e9aae4c1" src="https://github.com/user-attachments/assets/bdd3eaf0-6fcf-4084-bf32-b5bf11005e98" />

---
### 四、 潜在注意点与可优化空间

* **Pickle 跨环境/版本兼容性**：`.pkl` 依赖 Python、NumPy、Pandas 的序列化格式，适合本地或同环境流水线传递；若需跨语言、长期归档或海量向量检索，后续可考虑 Parquet、`.npy` 或专用向量库（如 FAISS、Milvus、Qdrant）。
* **超长文本与显存/内存占用**：MiniLM 系列默认最大序列长度（`max_seq_length`）通常为 128 个词元（tokens），超出部分会被截断；若文本较长或数据量很大，可按需调整 `batch_size` 或在 `encode()` 中设置 `convert_to_numpy=True`。
* **输出变量命名与实际内容一致**：`df` 中虽然包含 `embedding_vector` 列，但代码中 `embeddings` 仍保留着原始矩阵，后续直接用 `embeddings` 做矩阵运算会更直观。
