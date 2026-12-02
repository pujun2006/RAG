FAISS_HierarchicalIndexing_Quantization.py代码将前面拆分的 **IVF（倒排聚类）** 与 **PQ（乘积量化）** 组合为 **`IndexIVFPQ`**，并加入了基于样本量的**自适应超参数规则**，体现了大规模向量检索中“先缩小候选桶、再压缩向量计算距离”的典型组合思路。

---

### 一、 `IndexIVFPQ` 的核心工作机制

`IndexIVFPQ` 是 **IVF（Inverted File）** 与 **PQ（Product Quantization）** 的融合索引：

1. **倒排粗筛（IVF）：** 先用 `quantizer` 把高维向量空间划分为 `n_clusters`（FAISS 中通常记作 `nlist`）个聚类桶。检索时只进入距离查询向量最近的 `nprobe` 个桶，减少需要比对的向量总量。
2. **乘积量化精算（PQ）：** 将原始向量切分为 `m` 个子向量，各自在子空间内通过聚类得到子质心（码本），并用 `nbits` 比特编码替代原始浮点子向量，大幅降低内存占用并加快距离近似计算。

---

---
<img width="871" height="648" alt="cda73fdb-8549-4b54-93f5-315eb65c8269" src="https://github.com/user-attachments/assets/2c0ae390-2319-4c5d-b43d-3fda17cd385a" />

如上图所示，原始向量先被拆分为多个 `subvectors`（子向量），每个子向量在各自的空间中寻找最近的 `closest centroid`（质心），最终映射为紧凑的编码值（`reproduction values`）。在 `IndexIVFPQ` 中，这一压缩过程发生在每个聚类桶对应的向量上。

---

### 二、 逐段代码解析

#### 1. 模型初始化与向量生成

```python
import os

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 国内镜像加速

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

model_name = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(model_name)

```

* 沿用镜像加速与 `all-MiniLM-L6-v2`（输出 `384` 维句向量）。
* `doc_embeddings = model.encode(documents, normalize_embeddings=True)` 对文档向量做 L2 归一化，使向量模长为 `1`。

#### 2. 自适应参数与 `IndexIVFPQ` 构建

```python
def create_optimized_index(embeddings):
    num_samples, dimension = embeddings.shape

    # 聚类桶数量 (nlist)
    n_clusters = 2 if num_samples < 100 else 100

    # 子向量切分数量 m (384 维可被 8 整除，384 / 8 = 48)
    m = 8

    # 量化比特数 nbits (2^nbits 为子质心数，训练样本数必须 >= 2^nbits)
    if num_samples < 256:
        nbits = 2  # 2^2 = 4 个子质心，适配当前 5 条数据小样本
    else:
        nbits = 8  # 2^8 = 256 个子质心，适用于生产大数据集

    # 构建 IndexIVFPQ
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFPQ(quantizer, dimension, n_clusters, m, nbits)

    # 训练与添加数据
    index.train(embeddings)
    index.add(embeddings)

    # 核心参数设置：查询时检索最近的 nprobe 个桶（平衡速度与召回率）
    index.nprobe = 2
    return index

```

* **`n_clusters`（聚类桶数）**：样本量小于 `100` 时设为 `2`，达到 `100` 及以上时设为 `100`。这避免了小数据集划分过多空桶或样本过少的桶。
* **`m = 8`**：将 `384` 维向量分为 `8` 个 `48` 维子向量（满足 `dimension % m == 0`）。
* **`nbits`（子质心编码位数）**：每个子空间拥有 $2^{\text{nbits}}$ 个聚类中心。当 `num_samples < 256` 时选用 `nbits = 2`（$4$ 个子质心），防止样本过少导致聚类训练不充分；当样本量更大时选用 `nbits = 8`（$256$ 个子质心，每子向量仅占 `1` 字节），兼顾压缩率与表达能力。
* **`faiss.IndexIVFPQ(quantizer, dimension, n_clusters, m, nbits)`**：组合粗量化器 `quantizer`、维度 `dimension`、桶数 `n_clusters`、子向量数 `m` 与编码位数 `nbits` 创建索引。
* **`index.train(embeddings)` 与 `index.add(embeddings)**`：先训练 IVF 聚类中心与 PQ 子空间码本，再将向量编码并写入倒排桶。
* **`index.nprobe = 2`**：查询时搜索距离最近的 `2` 个桶。由于本例 `n_clusters` 也为 `2`，实际上会检查全部 `2` 个桶，保证当前小数据集下的召回率。

#### 3. 检索函数与测试运行

```python
def optimized_search(query_text, index, top_k=3):
    query_embedding = model.encode([query_text], normalize_embeddings=True)
    distances, indices = index.search(query_embedding, top_k)
    results = [(documents[i], distances[0][j]) for j, i in enumerate(indices[0])]
    return results

```

* 对查询句 `"What is artificial intelligence?"` 进行归一化编码后调用 `index.search(query_embedding, top_k)`，返回前 `3` 条最相似文档及其近似 L2 距离。

---

### 三、 运行结果
<img width="880" height="126" alt="c0f053ad-543d-4972-b708-94cab5009005" src="https://github.com/user-attachments/assets/a150b009-aaa9-4c1a-8837-494867331f25" />

---
### 四、 关键参数与工程落地提示

1. **`n_clusters` 与 `nprobe` 的调优关系：**
在真实大规模数据中，`n_clusters` 通常远大于 `2`（例如根据数据量设为数百到数千），而 `nprobe` 一般远小于 `n_clusters`（如 `8`～`64`）。增大 `nprobe` 会提高召回率，但会增加距离计算量与延迟。
2. **量化带来的距离近似误差：**
`IndexIVFPQ` 计算的是经过 PQ 码本近似后的距离，因此其距离数值与排序可能与精确搜索（`IndexFlatL2`）略有差异。在 RAG 场景中，若对排序精度要求较高，常将其作为第一阶段快速召回，再配合重排序模型（Reranker）精排。
3. **训练数据量建议：**
尽管代码对小样本做了 `nbits = 2` 的兜底，但在实际生产中，IVF 与 PQ 的聚类质心通常需要足够多的样本（例如数万到数十万条）才能学到稳定的分布特征；若数据量较小，直接使用 `IndexFlat` 或 `IndexHNSW` 往往更稳妥。
