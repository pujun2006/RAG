5.2_linear_search.py代码实现了一个**基于暴力遍历的线性向量检索（Linear / Flat Search）**，支持欧氏距离（Euclidean Distance）**和**余弦相似度（Cosine Similarity）两种度量方式，并返回最相似的 `top_k` 条向量及其索引与得分/距离。

---

### 一、 依赖导入与测试数据

```python
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity

```

* **`numpy`**：用于构建向量矩阵和执行数组排序。
* **`sklearn.metrics.pairwise`**：提供批量计算成对距离（`euclidean_distances`）与余弦相似度（`cosine_similarity`）的工具函数。

```python
data_vectors = np.array([
    [0.1, 0.2, 0.3],  # 索引 0
    [0.4, 0.5, 0.6],  # 索引 1
    [0.7, 0.6, 0.9],  # 索引 2
    [0.2, 0.3, 0.4],  # 索引 3
    [0.9, 0.6, 0.1],  # 索引 4
])

query_vector = np.array([0.15, 0.25, 0.35])

```

* `data_vectors` 是一个形状为 `(5, 3)` 的二维数组，代表 **5 条 3 维向量**（行索引 `0 ~ 4` 即为向量 ID）。
* `query_vector` 是一条形状为 `(3,)` 的一维查询向量。

> **语法小提示**：代码末尾多了一个 `|` 符号，在合法的 Python 脚本中会导致 `SyntaxError`，运行时需要去掉。

---

### 二、 核心函数 `linear_search` 逐行解析

```python
def linear_search(query_vector, data_vectors, metric='euclidean', top_k=3):

```

* **参数说明**：
* `query_vector`：查询向量（一维数组）。
* `data_vectors`：向量库矩阵（二维数组，每行一条向量）。
* `metric`：距离/相似度度量方式，默认 `'euclidean'`，可选 `'cosine'`。
* `top_k`：返回最匹配的前 $K$ 个结果，默认 `3`。



#### 1. 欧氏距离分支（`metric == 'euclidean'`）

```python
if metric == 'euclidean':
    distances = euclidean_distances([query_vector], data_vectors)[0]
    sorted_indices = np.argsort(distances)[:top_k]
    results = [(idx, distances[idx]) for idx in sorted_indices]

```

* **`[query_vector]`**：`euclidean_distances` 要求输入二维数组（形状 `(1, 3)`），用方括号包一层将其转为 `1 × 3` 矩阵。
* **`[0]`**：函数返回形状为 `(1, 5)` 的二维结果矩阵，取 `[0]` 降为一维长度 `5` 的距离数组。欧氏距离**越小表示越近**。
* **`np.argsort(distances)[:top_k]`**：返回按距离**升序**排列后的原数组索引，再切片取前 `top_k` 个。
* **结果组装**：生成 `(向量索引, 欧氏距离)` 元组列表。

#### 2. 余弦相似度分支（`metric == 'cosine'`）

```python
elif metric == 'cosine':
    scores = cosine_similarity([query_vector], data_vectors)[0]
    sorted_indices = np.argsort(-scores)[:top_k]
    results = [(idx, scores[idx]) for idx in sorted_indices]

```

* **`cosine_similarity`**：计算向量夹角余弦值，范围通常在 `[-1, 1]`（非负向量时在 `[0, 1]`），**越大表示越相似**。
* **`np.argsort(-scores)`**：`np.argsort` 默认升序，对 `scores` 取负号 `-scores` 后升序排列，等价于按相似度**降序**排列，再取前 `top_k` 个索引。

#### 3. 异常处理

```python
else:
    raise ValueError("不支持的度量方法。选择 'euclidean' 或 'cosine'")

```

* 传入不支持的 `metric` 值时抛出 `ValueError`，防止静默出错。

---

### 三、 运行结果与逻辑验证

从数值直觉上看，`query_vector = [0.15, 0.25, 0.35]` 刚好介于索引 `0`（`[0.1, 0.2, 0.3]`）和索引 `3`（`[0.2, 0.3, 0.4]`）的正中间，两者与查询向量的距离都是 $\sqrt{0.05^2 \times 3} \approx 0.0866$，且方向一致（余弦相似度接近 `1.0`）；其次是索引 `1`（`[0.4, 0.5, 0.6]`）。

因此运行后会输出：

* **欧氏距离**：索引 `0` 和 `3` 并列最前（约 `0.0866`），随后是索引 `1`（约 `0.4330`）。
* **余弦相似度**：索引 `0`、`3`、`1` 方向高度一致，相似度均非常接近 `1.0000`（其中 `0` 与 `3` 与查询向量共线，相似度为 `1.0000`）。
<img width="369" height="258" alt="1d18eb42-34f1-42df-9c4b-457cbc3c4a00" src="https://github.com/user-attachments/assets/4a782836-0ded-431a-be84-956ce68d584d" />

---

### 四、 性能特点与工程改进方向

| 维度 | 当前实现表现 | 实际工程改进建议 |
| --- | --- | --- |
| **精度** | **精确检索（100% 召回）**，无近似误差 | 适合作为 ANN 索引召回率评测的 Ground Truth |
| **时间与内存复杂度** | 每次查询计算全量 $N$ 条向量，复杂度 $O(N \cdot D)$；数据量大时 `sklearn` 每次调用都会重新计算全库 | 向量库固定且做余弦相似度时，可先对向量做 **L2 归一化**，再用矩阵乘法 `data_norm @ query_norm` 计算内积，速度更快 |
| **边界情况** | 若 `top_k > len(data_vectors)`，切片 `[:top_k]` 不会报错，会返回全部条数；若传入空 `data_vectors`，`euclidean_distances` 会报错 | 生产环境中建议校验 `data_vectors` 非空及维度一致性 |
