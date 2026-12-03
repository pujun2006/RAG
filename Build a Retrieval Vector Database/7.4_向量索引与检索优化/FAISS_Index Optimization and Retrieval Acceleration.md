FAISS_Index Optimization and Retrieval Acceleration.py代码演示了基于 **SentenceTransformer (`BAAI/bge-small-zh-v1.5`)** 与 **FAISS** 构建中文向量检索系统，并对比了三种检索方案的**查询耗时**与 **Recall@K（召回率）**：

1. **基线精确检索（`IndexFlatIP`）**：暴力计算内积，召回率基准为 `1.0000`。
2. **近似量化检索（`IndexIVFPQ`）**：通过“倒排桶聚类（IVF）+ 乘积量化（PQ）”压缩向量、加速检索，测试不同 `nprobe` 下的速度与召回权衡。
3. **分片检索（`IndexShards` + `IndexIDMap`）**：将向量库拆分为多个分片并维护全局 ID 映射，汇总各分片 Top-K 结果。

---

### 一、 核心流程拆解

#### 1. 语料构造与向量编码（第 1–2 部分）

* **语料生成**：用 10 条中文技术文本循环拼接 `（补充说明 #i）` 生成 300 条文档，并分配 `1001 ~ 1300` 的 `document_id`。300 条样本满足 `nbits=8`（每个子空间 $2^8 = 256$ 个聚类中心）所需的训练数据量门槛（通常建议至少 $2^{\text{nbits}}$ 条同分布向量）。
* **归一化与内积等价性**：调用 `model.encode(..., normalize_embeddings=True)` 将 384 维向量单位化后，**内积（Inner Product, `IP`）等价于余弦相似度**，值越大表示越相似。

#### 2. 评估指标与基准测试（第 2 部分函数）

* `compute_recall_at_k`：将近似/分片检索返回的 Top-K 索引集合与精确检索 `gt_indices` 的 Top-K 集合求交集，计算平均召回比例（自动过滤掉 FAISS 填充的无效索引 `-1`）。
* `benchmark_search`：先做一次预热查询，再循环 `repeats=20` 次取平均单次批量查询耗时（毫秒），减少冷启动与 JIT/缓存波动对计时的干扰。

#### 3. 精确检索基线：`IndexFlatIP`（第 3 部分）

* 不做任何压缩与索引剪枝，直接全量计算查询向量与 300 条文档向量的内积并排序。
* 小数据集（如 300 条）上耗时极短，适合作为评估近似检索精度的 **Ground Truth**。

#### 4. 乘积量化倒排索引：`IndexIVFPQ`（第 4 部分）

核心参数配置：

* `quantizer = faiss.IndexFlatIP(d)`：用于分配倒排桶的粗量化器。
* `nlist = 8`：将向量空间划分为 8 个倒排聚类桶（Voronoi cells）。
* `m = 8`、`nbits = 8`：384 维向量均分为 `8` 个子向量（每段 $384 / 8 = 48$ 维）；每个子空间训练 $2^8 = 256$ 个码字（centroid），每条向量最终压缩为 8 字节的编码，大幅降低内存占用。
* **`train` 与 `add**`：必须先 `train` 学习聚类中心和码本，再 `add` 写入向量。
* **`nprobe` 参数实验（`[1, 2, 4, 8]`）**：控制查询时搜索几个最近的倒排桶。`nprobe` 越大，召回率越高、耗时越长；当 `nprobe == nlist` 时会扫描全部桶，近似退化为全库扫描（但仍受 PQ 量化误差影响，Recall 不一定严格为 1）。

#### 5. 多分片检索：`IndexShards` + `IndexIDMap`（第 5 部分）

* 按 `num_shards = 2` 将 `doc_embeddings` 切分为两块，每块构建 `IndexFlatIP` 并用 `IndexIDMap.add_with_ids(sub_vectors, sub_ids)` 绑定原始行号区间（`0..149`、`150..299`）。
* `IndexShards` 将多个子索引聚合为一个统一入口，查询时会分别检索各分片并合并全局 Top-K。由于每个分片内部仍是 `IndexFlatIP`（未做 PQ 压缩），其召回率通常接近甚至等于全局精确检索（除非存在分片边界/分数分布差异，此处为全量精确分片，理论召回极高）。

---

### 二、 运行结果
<img width="535" height="124" alt="b720d3dd-54c4-4b28-ab0b-f032c03fdad5" src="https://github.com/user-attachments/assets/e9533101-2dd9-45fe-a2c9-5c8bc9525410" />
<img width="930" height="695" alt="bcda8939-dbd1-4ecb-8fd9-ac04822f991f" src="https://github.com/user-attachments/assets/42293bf8-02d3-45ef-b6f5-f759a5179300" />
<img width="875" height="130" alt="2d756eeb-3514-43e0-aef9-7e07c974f671" src="https://github.com/user-attachments/assets/9d9d2cf6-2c92-490a-b02e-e55feb6a6c46" />



---
### 三、 三种检索方案对比

| 方案 | 索引结构 | 内存与压缩特点 | 关键调优参数 | 适用场景 |
| --- | --- | --- | --- | --- |
| **精确内积** | `IndexFlatIP` | 无压缩，完整保存 384×4 字节 float32 向量 | 无（全量计算） | 小规模库、高精度基准、精排阶段 |
| **倒排乘积量化** | `IndexIVFPQ` | 向量有损压缩（8 字节/条），内存省、速度快 | `nlist`、`m`、`nbits`、`nprobe` | 百万级以上大库、内存受限、可接受少量召回损失 |
| **分片映射检索** | `IndexShards` + `IndexIDMap` | 支持按分片拆分管理与自定义 ID 映射 | `num_shards`、单分片索引类型 | 数据分块管理、多分片扩展、保留原始业务/行号 ID |

---

### 四、 潜在细节与工程注意事项

1. **语料样本多样性偏低**：当前语料由 10 条模板加编号生成，文本高度相似，会导致向量空间局部聚集，实际业务中建议用真实业务语料训练 `IndexIVFPQ`，并确保训练样本数充足。
2. **ID 映射一致性**：分片部分传入的是 `np.arange(start, end)`（即 `df` 的行索引 `0~299`），因此后续通过 `df.iloc[global_idx]` 取回文本与 `document_id` 是匹配的；若改为直接传入 `df["document_id"]`（`1001~1300`），后续就不能直接用 `df.iloc[global_idx]`，而应改用 `df.set_index("document_id").loc[global_idx]`。
3. **小数据量下的耗时现象**：300 条数据量很小，IVFPQ 涉及桶分配与查表开销，在极小库上未必比 `IndexFlatIP` 更快；其优势主要体现在**十万/百万级以上数据**与**内存占用控制**上。
