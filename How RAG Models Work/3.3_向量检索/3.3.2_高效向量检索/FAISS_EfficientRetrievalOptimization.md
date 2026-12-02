FAISS_EfficientRetrievalOptimization.py代码完整实现了三种典型的 **FAISS 索引方案**：精确暴力搜索（`IndexFlatL2`）、倒排聚类索引（`IndexIVFFlat`）以及乘积量化压缩索引（`IndexPQ`），用于对比不同索引机制下的检索结果与工程设计细节。

---

### 一、 环境配置、模型加载与向量归一化

```python
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像加速

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

```

* **`os.environ["HF_ENDPOINT"] = "[https://hf-mirror.com](https://hf-mirror.com)"`**：在导入 `sentence_transformers` 之前设置 Hugging Face 镜像地址，缓解国内网络下载模型权重时的超时或慢速问题。
* **`np`**：虽然代码中未直接显式调用 `np.` 函数，但 `SentenceTransformer.encode()` 默认返回 `numpy.ndarray`，FAISS 也依赖 NumPy 数组进行矩阵输入输出。

```python
doc_embeddings = model.encode(documents, normalize_embeddings=True)

```

* **`normalize_embeddings=True`**：对每个句向量做 **L2 归一化**（使其模长 $\Vert{}\mathbf{v}\Vert{}_2 = 1$）。
* **几何意义**：在单位超球面上，归一化后的向量之间满足 $\Vert{}\mathbf{u} - \mathbf{v}\Vert{}_2^2 = 2 - 2(\mathbf{u} \cdot \mathbf{v})$，因此使用 L2 距离排序与余弦相似度排序在单调性上是一致的。同时，查询向量在 `search_index` 中也开启了 `normalize_embeddings=True`，保证文档向量与查询向量处于同一归一化尺度。

---

### 二、 三种 FAISS 索引实现解析

#### 1. 基础暴力搜索索引：`IndexFlatL2`

```python
def create_basic_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

```

* **`Flat`**：不经过聚类分区或向量压缩，直接存储完整原始向量并在检索时逐条计算 L2 距离。
* **特点**：召回率最高（精确搜索），实现简单；但数据量增长时查询耗时线性上升，适合小规模数据或作为其他近似索引的精度基准。

#### 2. 倒排聚类索引：`IndexIVFFlat`

```python
def create_clustered_index(embeddings, n_clusters=2):
    dimension = embeddings.shape[1]
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, n_clusters, faiss.METRIC_L2)

    index.train(embeddings)  # 训练聚类中心
    index.add(embeddings)
    index.nprobe = 2  # 核心设置：查询时搜索最近的 2 个聚类桶（提升召回率）
    return index

```

* **`quantizer` 与 `n_clusters**`：先用 `quantizer`（此处为 `IndexFlatL2`）作为粗量化器，通过 `index.train(embeddings)` 将向量空间划分为 `n_clusters`（示例为 `2`）个聚类中心。
* **`index.add(embeddings)`**：将每条向量分配到最近的聚类中心对应的倒排列表中。
* **`index.nprobe = 2`**：控制查询时扫描的聚类桶数量。示例共有 `2` 个桶且设 `nprobe = 2`，相当于检索全部桶（召回率最高，但失去分区剪枝的加速效果）；实际大数据场景中通常 `n_clusters` 较大，而 `nprobe` 取较小的正整数以平衡速度与召回率。

#### 3. 乘积量化压缩索引：`IndexPQ`

```python
def create_quantized_index(embeddings):
    dimension = embeddings.shape[1]
    m = 8  # 子向量数量 (384 / 8 = 48)

    num_samples = embeddings.shape[0]
    if num_samples < 256:
        nbits = 2  # 2^2 = 4 个聚类中心，适用于小测试集
    else:
        nbits = 8  # 2^8 = 256 个聚类中心，适用于生产级大数据集

    index = faiss.IndexPQ(dimension, m, nbits)
    index.train(embeddings)
    index.add(embeddings)
    return index

```

* **`m = 8`**：将 `384` 维向量均匀切分为 `8` 个 `48` 维子向量（要求 `dimension` 能被 `m` 整除）。
* **`nbits` 与聚类中心数**：每个子空间各自训练 $2^{\text{nbits}}$ 个聚类中心（码本），并用 `nbits` 比特的索引编码替代原始浮点子向量，从而大幅压缩内存占用。
* **防报错保护逻辑**：当样本量很少（如本例只有 `5` 条文档，`num_samples < 256`）时，若强行使用 `nbits = 8`（需要为 `256` 个聚类中心训练），样本数不足容易导致聚类警告或训练效果差；代码动态降级为 `nbits = 2`（仅 `4` 个聚类中心），使小数据集测试也能顺利运行。
* **代价**：由于经过子空间量化压缩，距离计算属于近似估计，通常存在一定精度损失，更适合内存受限的大规模向量库。

---

### 三、 检索函数与对比测试输出

```python
def search_index(query_text, index, top_k=3):
    query_embedding = model.encode([query_text], normalize_embeddings=True)
    distances, indices = index.search(query_embedding, top_k)
    results = [(documents[i], distances[0][j]) for j, i in enumerate(indices[0])]
    return results

```

* 函数接收任意已构建的 `index`（`Flat`、`IVFFlat` 或 `PQ`），统一编码查询句并检索前 `top_k=3` 条结果。
* 末尾测试段用 `"How does machine learning work?"` 依次查询三种索引，打印匹配文档及对应距离，方便直观对比不同索引的排序与距离数值差异。

---

### 四、 运行结果
<img width="974" height="629" alt="21a7bb73-5eef-4dbf-997d-bd3155c4acad" src="https://github.com/user-attachments/assets/56ff7cfd-a917-453c-80d3-a6a4fd4bc48e" />

---
### 五、 补充注意事项

1. **小样本训练的局限性：** 本示例 `documents` 仅有 5 条，用于演示 API 调用与防报错分支非常直观；但 `IndexIVFFlat` 和 `IndexPQ` 的统计聚类在大规模语料下才能体现出真实的压缩与加速收益。
2. **索引维度与参数约束：** `dimension` 必须能被 `m` 整除（`384 % 8 == 0`）；若更换其他 Embedding 模型（例如维度变为 `768` 或 `1024`），需确保 `dimension % m == 0`。
