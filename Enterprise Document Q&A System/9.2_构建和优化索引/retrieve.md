retrieve.py代码承接上一轮生成的 `embeddings.npy` 和 `doc_ids.npy`，使用 **FAISS**（Facebook AI Similarity Search）构建了两种向量检索索引（精确暴力检索与倒排聚类近似检索），并完成了向量相似度查询测试。

---

### 一、 核心流程概览

```text
加载 float32 向量 + int64 ID → 构建 IndexFlatL2 + IndexIDMap（精确检索）
                             → 构建 IndexIVFFlat + IndexIDMap（聚类近似检索，需 train）
                             → 执行 Top-K 检索，返回距离矩阵 D 与业务 ID 矩阵 I

```

---

### 二、 分步详细说明

#### 1. 加载向量与业务 ID（Step 1）

```python
embeddings = np.load("embeddings.npy").astype("float32")
doc_ids = np.load("doc_ids.npy").astype("int64")

```

* **数据类型要求**：FAISS 向量矩阵通常需要连续的 `float32`；自定义 ID 数组需要 `int64`（64 位整型），否则传入 `add_with_ids` 时容易报错或发生类型不匹配。
* `num_vectors, dimension = embeddings.shape` 分别获取向量总数（如 `3`）和特征维度（如 `512`）。

#### 2. 索引方式 1：暴力精确检索 `IndexFlatL2` + `IndexIDMap`（Step 2）

```python
flat_index = faiss.IndexFlatL2(dimension)
index_flat = faiss.IndexIDMap(flat_index)
index_flat.add_with_ids(embeddings, doc_ids)

```

* **`IndexFlatL2`**：在全量向量空间中计算查询向量与每个存储向量的 **L2 欧氏距离平方**（值越小越相似）。优点是 **100% 精确（召回率 1.0）**、无需训练；缺点是数据量很大时查询开销线性增长。
* **`IndexIDMap`**：默认 FAISS 索引只按插入顺序维护 `0, 1, 2...` 的内部行号。套上 `IndexIDMap` 后，可通过 `add_with_ids` 将向量与自定义 `doc_ids`（如 `1, 2, 3` 或业务主键 ID）绑定，检索结果直接返回业务 ID。

#### 3. 索引方式 2：倒排聚类检索 `IndexIVFFlat` + `IndexIDMap`（Step 3）

```python
if num_vectors < 100:
    nlist = 1
else:
    nlist = int(np.sqrt(num_vectors))

quantizer = faiss.IndexFlatL2(dimension)
ivf_index = faiss.IndexIVFFlat(quantizer, dimension, nlist, faiss.METRIC_L2)
index_ivf = faiss.IndexIDMap(ivf_index)

index_ivf.train(embeddings)
index_ivf.add_with_ids(embeddings, doc_ids)
faiss.downcast_index(index_ivf.index).nprobe = min(5, nlist)

```

* **聚类中心数 `nlist**`：IVF（Inverted File）先用聚类算法把向量空间划分成 `nlist` 个桶（Voronoi 单元）。小样本时若 `nlist` 过大，每个簇分不到足够向量会导致聚类训练失败或警告，因此代码对 `num_vectors < 100` 做了兜底设为 `1`。
* **`quantizer` 与 `train**`：`IndexIVFFlat` 需要先用 `quantizer`（这里用 `IndexFlatL2` 作为粗量化器）对样本做聚类训练（`train`），学习出各个簇中心，再调用 `add_with_ids` 将向量分配到对应倒排列表并绑定 ID。
* **`nprobe`**：检索时只搜索距离查询向量最近的 `nprobe` 个聚类簇，而不是全部 `nlist` 个簇。`nprobe` 越大越接近精确检索但越慢，越小越快但可能漏检跨簇的近邻。这里用 `faiss.downcast_index(index_ivf.index)` 将底层索引指针向下转换为 `IndexIVFFlat` 实例以安全设置 `.nprobe`。

#### 4. 执行 Top-K 检索测试（Step 4）

```python
query_vector = embeddings[0].reshape(1, -1)
k = min(3, num_vectors)
D_flat, I_flat = index_flat.search(query_vector, k)

```

* `query_vector` 需为 2D 数组，形状 `(nq, dimension)`（此处用第 0 条向量测试，形状 `(1, 512)`）。
* `k = min(3, num_vectors)` 防止样本数少于 `3` 时越界。
* `search` 返回两个形状均为 `(nq, k)` 的数组：
* `D`（Distances）：对应的 L2 距离（`embeddings[0]` 查自身时距离约为 `0.0000`）。
* `I`（Indices / IDs）：匹配到的文档 ID（若未找到足够结果，可能返回 `-1`）。



---

### 三、 对比与实用注意点

| 维度 | `IndexFlatL2` + `IndexIDMap` | `IndexIVFFlat` + `IndexIDMap` |
| --- | --- | --- |
| **检索精度** | 精确（无近似损失） | 近似（受 `nlist` 与 `nprobe` 影响） |
| **是否需要 `train**` | 否 | 是（必须在 `add` 之前调用） |
| **适用规模** | 几万及以下、或要求零召回损失的场景 | 几十万到上千万级向量检索 |
| **内存占用** | 完整存储原始向量 | 存原始向量 + 倒排索引结构 |

* **余弦相似度与 L2 距离的关系**：上一轮代码已对向量做过 **L2 归一化**（模长为 1）。对单位向量而言，L2 距离平方满足 $\Vert{}u - v\Vert{}^2 = 2 - 2\langle u, v \rangle$，因此排序结果与余弦相似度一致；若希望直接按内积/余弦相似度打分，可使用 `IndexFlatIP` 或 `faiss.METRIC_INNER_PRODUCT`。
* **索引持久化**：构建好的索引可通过 `faiss.write_index(index_flat, "flat.index")` 和 `faiss.read_index("flat.index")` 保存与复用，无需每次重启都重新建库。
---
### 四、 运行结果
<img width="546" height="424" alt="c70ce9eb-c0e4-4960-b666-ef0d6900c4de" src="https://github.com/user-attachments/assets/4af4f83d-9b2f-4902-b4f9-d5767cb004af" />
