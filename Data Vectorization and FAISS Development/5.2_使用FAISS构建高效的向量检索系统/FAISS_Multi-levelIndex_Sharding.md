FAISS_Multi-levelIndex_Sharding.py代码把前文讨论的多级复合索引（`IVF1000,PQ16`）与 **FAISS 原生分片容器（`IndexShards`）** 落地为可运行示例：

* **Step 1（`IVF1000,PQ16`）**：先用 1000 个倒排桶缩小候选范围，再把 128 维向量切成 16 段做乘积量化（每段 8 维、8 bit 编码），兼顾**粗筛剪枝**与**高压缩比**。
* **Step 2（`IndexShards`）**：把 10 万条向量切成 4 个分片，每个分片各自训练并维护 `IVF250,Flat` 子索引；通过 `IndexShards` 统一发起检索，底层自动并行查各分片并归并全局 Top-5。

---

### 一、 Step 1：多级索引 `IVF1000,PQ16` 解析

```python
num_clusters = 1000
index_ivf_pq = faiss.index_factory(dimension, f"IVF{num_clusters},PQ16")

index_ivf_pq.train(data_vectors)
index_ivf_pq.add(data_vectors)
index_ivf_pq.nprobe = 20
distances_pq, indices_pq = index_ivf_pq.search(query_vector, k)

```

* **工厂字符串 `IVF1000,PQ16` 的含义**：
* `IVF1000`：粗量化阶段用 K-means 生成 `1000` 个聚类中心（倒排桶），10 万条向量平均每桶约 100 条。
* `PQ16`：细粒度编码阶段把 `128` 维均分为 `16` 个子向量（每段 `128 / 16 = 8` 维），每个子向量默认用 `8` bit（即 256 个质心）编码。原本单条 `float32` 向量占 `128 × 4 = 512` 字节，压缩后仅占 `16` 字节（约 32 倍压缩）。


* **两级检索与参数配合**：
1. `train(data_vectors)` 同时完成 IVF 质心聚类与 16 个子空间的 PQ 码本训练；数据量提升至 `100000` 后，训练样本也更充足。
2. `nprobe = 20` 表示单次查询先找最近的 `20` 个桶，再在桶内通过查表快速估算 PQ 距离并取 Top-5。由于 PQ 编码有压缩误差，返回的平方 L2 距离是**近似估计值**。



---

### 二、 Step 2：原生分片索引 `IndexShards` 解析

```python
num_shards = 4
shard_size = num_vectors // num_shards

shards_index = faiss.IndexShards(dimension, True, True)

for i in range(num_shards):
    shard_data = data_vectors[i * shard_size : (i + 1) * shard_size]

    sub_index = faiss.index_factory(dimension, "IVF250,Flat")
    sub_index.train(shard_data)
    sub_index.add(shard_data)
    sub_index.nprobe = 10

    shards_index.add_shard(sub_index)

distances_shards, indices_shards = shards_index.search(query_vector, k)

```

* **`faiss.IndexShards(dimension, threaded, successive_ids)`**：
* 第二个参数 `True`（`threaded`）：启用多线程并行在各个分片上执行检索。
* 第三个参数 `True`（`successive_ids`）：按添加分片的顺序为各分片自动编排连续的全局 ID（例如分片 0 对应 `0..24999`，分片 1 对应 `25000..49999`，以此类推），因此输出可直接对应原始 `data_vectors` 的行号。


* **各分片独立建索引（`IVF250,Flat`）**：
* 每个分片有 `25000` 条向量、划分 `250` 个桶（平均每桶约 100 条），桶内用 `Flat` 保存未压缩向量，因此 `distances_shards` 是各分片内精确的平方 L2 距离。
* 注意 `sub_index.nprobe = 10` 是在**子索引**上设置的：每个分片各搜 10 个桶，4 个分片合计扫描约 40 个桶。


* **全局 Top-K 归并**：`shards_index.search(...)` 会汇总 4 个分片各自的候选结果，按 L2 距离从小到大选出全局 Top-5。

---

### 三、 两种方案对比与工程细节

| 对比维度 | Step 1：`IVF1000,PQ16` | Step 2：`IndexShards`（4 × `IVF250,Flat`） |
| --- | --- | --- |
| **核心侧重点** | 单索引内的**多级分区 + 高压缩** | 多子索引的**水平切分 + 并行归并** |
| **向量存储方式** | 桶内存 PQ 压缩编码（内存小） | 桶内存原始 `float32`（内存大，精度高） |
| **ID 行为** | 内部行号（`0 .. ntotal-1`） | `successive_ids=True` 时按分片顺序连续映射为全局行号 |
| **适用场景** | 单机内存受限、数据规模较大且可接受量化误差 | 需并行加速、分片独立建索引或后续扩展到多设备管理 |

---
### 四、 运行结果
<img width="556" height="623" alt="112ac736-2d5b-4fd3-ba49-afa41d299c8b" src="https://github.com/user-attachments/assets/369a7eea-a1f1-4d19-a389-5fa84f65c7eb" />

#### 实践注意点

1. **分片独立训练的差异**：Step 2 中每个分片各自调用 `sub_index.train(shard_data)`，4 个子索引的 K-means 质心并不完全相同；如果各分片数据分布差异大，可能出现分片间召回均衡性差异。
2. **默认 `L2` 度量**：本例中 `index_factory` 未显式指定度量方式，默认使用 `METRIC_L2`（平方欧氏距离）；若改用内积检索，需在工厂字符串或索引参数中明确指定并注意排序方向。
3. **随机向量特性**：`np.random.rand` 生成的是均匀分布随机向量，高维下最近邻距离区分度较弱，实际业务中用文本、图像等稠密 Embedding 测试时，召回率与延迟表现会更有参考意义。
