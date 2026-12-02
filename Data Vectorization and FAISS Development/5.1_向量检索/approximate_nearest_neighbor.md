approximate_nearest_neighbor.py代码使用 **FAISS** 构建了一个基于 **IVF-Flat**（倒排文件 + 原始浮点向量存储）的近似最近邻检索索引，并在随机生成的 126 维向量库中执行 Top-5 欧氏距离（$L_2$）检索。

相比前面介绍的暴力线性搜索，IVF 先通过聚类把空间切分成多个桶，查询时只扫描部分最相关的桶，从而减少距离计算次数。

---

### 一、 构造示例数据与维度设置

```python
data_vectors = np.random.rand(10000, 126).astype('float32')
query_vector = np.random.rand(1, 126).astype('float32')

dimension = 126
nlist = 100

```

* **`data_vectors`**：形状 `(10000, 126)`，表示 **10,000 条 126 维**向量。FAISS 要求输入为连续的 `float32` 数组（`.astype('float32')`），否则容易触发类型或内存布局错误。
* **`query_vector`**：形状 `(1, 126)`，表示 **1 条 126 维**查询向量（FAISS 的 `search` 接口默认接收二维矩阵 `(nq, d)`，`nq` 为查询条数）。
* **`dimension = 126`**：向量维度，需与数据矩阵列数保持一致。
* **`nlist = 100`**：倒排桶（聚类中心 / Voronoi 单元）的数量，这里将 10,000 条向量划分为 100 个簇，平均每个簇约 100 条向量。

---

### 二、 创建粗量化器与 `IndexIVFFlat`

```python
quantizer = faiss.IndexFlatL2(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

```

* **`quantizer = faiss.IndexFlatL2(dimension)`**：粗量化器（Coarse Quantizer），负责通过精确的 $L_2$ 距离（平方欧氏距离）将向量分配到最近的聚类中心。
* **`faiss.IndexIVFFlat(quantizer, dimension, nlist)`**：
* **IVF**：使用倒排列表按簇保存向量索引。
* **Flat**：桶内仍保留完整的 `float32` 原始向量（不做 PQ 压缩），因此桶内计算距离时没有量化压缩损失，召回率高于 `IndexIVFPQ`，但内存占用高于压缩索引。
* 注释提到的“按位置参数传入”是指按 `(quantizer, d, nlist)` 顺序构造（也可显式传入 `metric_type`，默认即为 `faiss.METRIC_L2`）。



---

### 三、 训练索引与添加向量

```python
index.train(data_vectors)
index.add(data_vectors)
print(f"FAISS索引已创建并添加向量，总数：{index.ntotal}")

```

* **`index.train(data_vectors)`**：IVF 需要先学习聚类中心（底层运行 K-Means），只有训练完成后才能知道每个桶的质心位置。若数据量很大，通常可传入采样后的子集做训练以加快速度。
* **`index.add(data_vectors)`**：将向量分配到各自最近的质心对应的倒排桶中；`index.ntotal` 会变为 `10000`。

---

### 四、 设置 `nprobe` 并执行检索

```python
k = 5
index.nprobe = 10
distances, indices = index.search(query_vector, k)

```

* **`index.nprobe = 10`**：查询时探测的聚类桶数量（总共 `nlist = 100` 个桶，这里搜索最靠近 `query_vector` 质心的 10 个桶）。
* `nprobe` 越大，搜索范围越广，**召回率越高**，但计算量与延迟上升。
* 当 `nprobe == nlist` 时，会遍历所有桶，退化为全量暴力搜索。


* **`index.search(query_vector, k)`**：返回两个形状均为 `(1, k)` 的二维数组：
* `distances`：对应结果的 $L_2$ 距离（FAISS 中 `IndexFlatL2` / `IndexIVFFlat` 默认返回的是**平方欧氏距离** $\Vert{}x - y\Vert{}_2^2$，非开方后的值）。
* `indices`：对应向量在 `data_vectors` 中的行索引（若某个桶为空或候选不足，可能出现 `-1`）。



```python
print("FAISS近似最近邻检索结果：")
for i in range(k):
    print(f"向量索引: {indices[0][i]}, 距离: {distances[0][i]:.4f}")

```

* 因为 `query_vector` 只有 1 条，所以取第 `0` 行 `indices[0][i]` 和 `distances[0][i]` 打印前 `k`（即 5）条结果。

---

### 五、 运行结果
<img width="419" height="190" alt="c1097d34-1785-4070-b532-42cfd4cabe57" src="https://github.com/user-attachments/assets/7d4c27c2-eacc-429c-ba72-4a87d8c5677d" />

---
### 六、 关键细节与调优要点

| 关注点 | 说明与建议 |
| --- | --- |
| **距离值含义** | `IndexIVFFlat` 在 `METRIC_L2` 下输出的是**平方欧氏距离**；若需要标准欧氏距离，可对 `distances` 开方（`np.sqrt`），但两者排序顺序完全一致。 |
| **余弦相似度使用** | FAISS 没有单独的 `IndexFlatCosine`，若需余弦相似度，通常先对向量做 **L2 归一化**（`faiss.normalize_L2`），再使用 `faiss.METRIC_INNER_PRODUCT`（内积即等于余弦相似度）。 |
| **参数经验值** | `nlist` 常见经验为 $\sqrt{N}$ 到 $4\sqrt{N}$ 之间（1 万条数据设 `100` 属于合理量级）；`nprobe` 初始可设为 `1` 到 `16`，再结合实际业务延迟与召回率指标调整。 |
| **随机数据特性** | 本例使用 `np.random.rand` 均匀随机分布，高维均匀随机向量之间距离差异较小，实际文本/图像 embedding 会有更明显的语义聚类结构。 |
