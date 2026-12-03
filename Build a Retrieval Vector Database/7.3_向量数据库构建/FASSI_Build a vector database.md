FASSI_Build a vector database.py代码完整演示了基于 **SentenceTransformer + FAISS** 构建本地中文向量检索库的端到端流程，涵盖了**向量生成、索引构建、语义检索、持久化保存与重新加载验证**。相比此前纯基于关键词/正则的分类标注脚本，这段代码已迈入**语义向量检索**阶段。

---

### 一、 核心功能与整体架构

代码按六个步骤推进：

1. **准备文本数据集：** 用 `pandas.DataFrame` 组织 5 条中文技术短句与 `document_id`。
2. **加载中文 Embedding 模型并批量向量化：** 调用 `BAAI/bge-small-zh-v1.5` 编码文本，开启向量归一化并转为 `float32`。
3. **构建 FAISS 索引并入库：** 获取向量维度，使用 `IndexFlatIP` 写入全部向量并核对入库数量。
4. **执行相似度检索：** 对查询文本做相同归一化编码，检索 Top-3 最相似文档并输出得分与原文。
5. **持久化索引到磁盘：** 将内存索引写入 `vector_index.faiss`。
6. **读盘验证检索一致性：** 重新加载索引文件执行同一查询，确认结果与加载前一致。

---

### 二、 分步骤详细解析

#### 1. 加载数据集

* 创建包含 `document_id`（1~5）和 `text` 的 `DataFrame`，作为后续检索结果回查原文与文档编号的映射表。

#### 2. 中文向量化（修正点 1 & 2）

* `SentenceTransformer("BAAI/bge-small-zh-v1.5")` 加载适配中文语义的嵌入模型。
* `model.encode(...)` 设置 `batch_size=32` 进行批处理，提高吞吐并降低显存/内存峰值压力；`show_progress_bar=True` 显示编码进度。
* `normalize_embeddings=True` 将每个向量的 L2 范数归一化为 1。数学上，当两个向量 u、v 均为单位向量（<img width="190" height="44" alt="54ba28de-be7f-4ada-9612-adaeb4864f3f" src="https://github.com/user-attachments/assets/6206f134-baf8-47ea-9615-96c0c2d659f7" />
）时，它们的内积与余弦相似度相等：

$$\cos\theta = \frac{\mathbf{u} \cdot \mathbf{v}}{\Vert{}\mathbf{u}\Vert{}_2 \Vert{}\mathbf{v}\Vert{}_2} = \mathbf{u} \cdot \mathbf{v}$$


* `.astype("float32")` 满足 FAISS 对单精度浮点数组的输入要求；`df["embedding"] = list(embeddings_matrix)` 将二维矩阵按行拆分为列表存入 DataFrame 列。

#### 3. 构建 FAISS 索引（修正点 3）

* `dimension = embeddings_matrix.shape[1]` 动态读取嵌入向量维度（如 `bge-small-zh-v1.5` 对应的维度数）。
* `faiss.IndexFlatIP(dimension)` 创建基于内积（Inner Product）的暴力精确检索索引（`Flat` 表示不压缩、不分区，遍历全部向量计算精确得分）。
* `index.add(embeddings_matrix)` 将所有文档向量加入索引；`index.ntotal` 返回索引中当前存储的向量总数。

#### 4. 检索测试

* `query_text = "如何开始学习Python编程？"` 同样经过 `model.encode([query_text], normalize_embeddings=True).astype("float32")` 转为二维查询向量（形状为 `(1, dimension)`）。
* `similarities, indices = index.search(query_embedding, k)` 返回形状均为 `(1, k)` 的结果矩阵：
* `similarities[0][i]`：第 `i+1` 名结果的内积得分（归一化后即余弦相似度，范围通常在 `[-1, 1]`，越接近 `1` 语义越相近）。
* `indices[0][i]`：匹配向量在 FAISS 索引中的行号（本例中与 `df` 的默认行索引 `0..4` 一一对应）。


* 循环打印 Top 1 至 Top 3 的 `document_id`、保留 4 位小数的相似度得分及原始 `text`。

#### 5 & 6. 索引持久化与重新加载验证

* `faiss.write_index(index, "vector_index.faiss")` 将索引结构与向量数据序列化保存到当前工作目录的 `vector_index.faiss`。
* `faiss.read_index("vector_index.faiss")` 从磁盘反序列化恢复索引，再次调用 `.search(...)` 验证持久化后检索结果完全一致，避免每次启动服务都重新计算全量向量。

---

### 三、 运行结果
<img width="431" height="189" alt="8642ad4c-355b-4ee7-9b44-c40afa783c1e" src="https://github.com/user-attachments/assets/93757bb3-42f1-4705-a008-31d995162faa" />
<img width="686" height="494" alt="15df3f3e-c604-4663-9f83-ce68cfccb361" src="https://github.com/user-attachments/assets/b10c931f-c815-4aaf-a93d-dc16151a73a7" />


---
### 四、 潜在问题与生产落地改进点

这段代码清晰展示了 FAISS 检索闭环，但在实际业务系统落地时需注意以下边界与工程细节：

* **索引行号与业务 ID 的映射风险：** 当前直接用 `indices[0][i]` 作为 `df` 行号取值；若后续发生删除、过滤或打乱行顺序，行号与 `document_id` 可能错位，建议显式维护 ID 映射表或使用支持 ID 映射的 FAISS 包装索引（如 `IndexIDMap`）。
* **原文与元数据未一并持久化：** `vector_index.faiss` 仅保存向量与索引结构，不包含 `df` 中的 `document_id`、`text` 或业务标签/分类/权限元数据，生产中需将原文与元数据同步存入关系库、文档库或外部元数据存储，按检索出的 ID 回查。
* **`IndexFlatIP` 的规模上限：** 暴力检索在几百到几万条数据下精确且快速，但数据量达到数十万、百万级以上时，延迟与内存消耗会明显上升，通常需切换为 `IndexIVFFlat`、`IndexHNSWFlat` 或搭配乘积量化（PQ）等近似检索索引。
* **检索结果边界校验：** 若库中文档总数小于 `k`，`index.search` 可能在越界位置返回 `-1` 作为索引占位，遍历结果时建议检查 `idx >= 0` 以防访问出错。
