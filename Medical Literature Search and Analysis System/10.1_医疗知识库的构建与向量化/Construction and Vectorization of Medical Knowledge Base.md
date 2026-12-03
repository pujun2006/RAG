Construction and Vectorization of Medical Knowledge Base.py代码实现了一个**支持后台定时增量更新的医学文献语义检索原型系统**。整体流程涵盖：嵌入模型初始化、数据抓取与清洗、FAISS 向量索引构建、相似度检索，以及通过后台守护线程（`daemon=True`）配合线程锁（`threading.Lock`）实现知识库的动态扩容与查询。

---

### 核心架构与分步解析

#### Step 1：嵌入模型与向量归一化

* **设备与模型**：自动检测 CUDA（有 GPU 用 `"cuda"`，否则用 `"cpu"`），加载 `BAAI/bge-small-en-v1.5` 文本嵌入模型。
* **归一化向量**：`generate_embedding` 调用 `model_embed.encode(..., normalize_embeddings=True)` 并转为 `float32`。由于向量已做 $L_2$ 归一化，后续在 FAISS 中使用**内积（Inner Product）**即等价于**余弦相似度**，取值范围通常在 `[-1, 1]`（语义越相近越接近 `1`）。

#### Step 2：数据抓取、清洗与判空保护

* **`fetch_medical_data`**：尝试请求 `api_url`（超时 5 秒）；若请求失败或网络不可达，则回退到本地 Mock 医学文献数据，保证脚本可离线/无外网直接跑通。
* **`clean_data`**：统一字段类型并去除 `title`、`abstract` 首尾空白；过滤掉标题或摘要为空的无效记录，返回标准列结构的 `pandas.DataFrame`。
* **空数据拦截**：若 `cleaned_df.empty`，直接抛出 `ValueError`，避免后续构建索引或查询时出现空数组异常。

#### Step 3：FAISS 索引与线程安全映射

* **批量向量化与索引**：对 `cleaned_df["abstract"]` 批量编码，创建 `faiss.IndexFlatIP(embedding_dim)`（暴力精确内积检索，适合中小规模数据集），并将向量写入索引。
* **映射与锁**：`id_to_index` 建立 FAISS 内部连续行号 `0..N-1` 到业务文献 `id` 的映射；`db_lock = threading.Lock()` 用于协调主线程检索与后台线程写入，防止并发读写导致状态不一致。

#### Step 4：语义检索（`search_similar_documents`）

* 将查询字符串编码为 `(1, dim)` 的 `float32` 向量。
* 在 `with db_lock:` 保护下执行 `index.search(query_embedding, top_k)`，`top_k = min(top_k, index.ntotal)` 防止 `k` 大于当前库总量。
* 过滤 `idx == -1`（未命中占位）或越界索引，拼接 `similarity_score`、`id`、`title`、`abstract` 返回结果列表。

#### Step 5：后台定时增量更新与验证

* **`update_knowledge_base_worker`**：循环 `time.sleep(interval)` 后抓取增量数据并清洗、编码。加锁后依次完成三件事：
1. 记录 `start_idx = index.ntotal` 并 `index.add(new_embeddings)`；
2. `pd.concat([cleaned_df, new_df], ignore_index=True)` 保持 DataFrame 行号与 FAISS 索引严格对齐；
3. 更新 `id_to_index[start_idx + offset] = doc_id`。


* **主线程演示**：启动 `daemon=True` 后台线程（传入 `interval=5` 覆盖函数默认参数 `10`），主线程 `time.sleep(6)` 等待至少一次增量更新完成后，再次调用 `search_similar_documents("targeted cancer treatment", top_k=2)` 验证新文献可被检索到。

---

### 运行结果
<img width="564" height="430" alt="5a7e4179-0db7-4189-bae0-179b6351a8a0" src="https://github.com/user-attachments/assets/33d1bdb0-8772-4f71-84de-729165332ca0" />
<img width="588" height="385" alt="4a87fed6-4c8d-4b19-9b61-e1be735cc2b1" src="https://github.com/user-attachments/assets/eebf10d4-6f35-47e5-84b2-f76f6edad805" />


---
### 潜在风险与工程改进建议

1. **生产环境应接入真实增量接口并去重**：当前 `update_knowledge_base_worker` 每次都返回同一条 Mock 文献（仅 `id` 拼了时间戳）。实际接入 API 时需按增量游标/时间戳拉取，并对已存在的文献 `id` 做去重或更新策略。
2. **DataFrame 拷贝与读写锁优化**：每次增量更新都执行 `cleaned_df = pd.concat(...)`，数据量增大时会有复制开销；且读多写少场景下，若对并发吞吐有更高要求，可评估读写锁或将元数据存入独立内存列表/数据库。
3. **持久化与索引规模演进**：`IndexFlatIP` 仅驻留在内存中，进程重启后增量数据会丢失，生产中通常需配合 `faiss.write_index` / `read_index` 做持久化；当文献量达到数十万至百万级以上时，可考虑 `IVF` 或 `HNSW` 等近似最近邻索引以平衡检索延迟与召回率。
