system optimization based on Caching and Parallel Processing.py代码实现了一个带 **线程安全 LRU 缓存** 和 **线程池并发调度** 的轻量级中文 **RAG（检索增强生成）** 原型，并对比了缓存命中与串行/并发执行的耗时表现。

---

### 核心架构与执行流程

整个流水线由 **检索（Embedding + FAISS）**、**生成（Qwen Instruct）**、**双层缓存（LRU）** 与 **并发调度（ThreadPoolExecutor）** 四部分组成：

1. **向量化与索引构建**：使用 `BAAI/bge-small-zh-v1.5` 将中文知识库编码为归一化向量（`normalize_embeddings=True`），存入 `faiss.IndexFlatIP`（内积索引；归一化向量下内积等价于余弦相似度）。
2. **缓存拦截（双检锁）**：查询先经过 `embed_cache` 和 `generate_cache`（均基于 `OrderedDict` + `threading.Lock` 实现）。未命中时获取 `model_infer_lock` 并再次检查缓存，防止多线程同时击穿导致重复推理。
3. **检索拼接 Prompt**：用查询向量检索 `top_k` 条相似文本，拼接为包含 `资料`、`问题`、`回答` 的提示词。
4. **LLM 生成与计时**：通过 `sync_time()` 在 CUDA 场景调用 `torch.cuda.synchronize()` 确保 GPU 异步任务完成后再记录 `time.perf_counter()`，保证延迟测量准确。

---

### 分模块详细说明

#### 1. 设备与高精度计时（`sync_time`）

* 自动检测 `cuda` 或 `cpu`。
* `sync_time()` 在 `device == "cuda"` 时执行 `torch.cuda.synchronize()`。由于 PyTorch 的 GPU 算子提交通常是异步的，缺少同步会导致测出的耗时只包含“下发指令时间”而非“真实计算完成时间”。

#### 2. 知识库与双模型初始化（Step 1）

* **Embedding 模型**：`BAAI/bge-small-zh-v1.5`，输出 `float32` 向量矩阵并建立 `IndexFlatIP` 精确检索索引。
* **生成模型**：`Qwen/Qwen2.5-0.5B-Instruct`，CUDA 下使用 `torch.float16` 降低显存占用并提升吞吐，CPU 下使用 `torch.float32`，随后调用 `.eval()` 切换到推理模式。

#### 3. 线程安全 LRU 缓存与推理互斥锁（Step 2）

* `ThreadSafeLRUCache` 封装 `OrderedDict` 与 `threading.Lock`：
* `get(key)`：命中时调用 `move_to_end(key)` 标记为最近使用，返回 `(value, True)`；未命中返回 `(None, False)`。
* `put(key, value)`：已存在则更新并移至末尾；达到 `maxsize` 上限时调用 `popitem(last=False)` 淘汰最久未使用的条目。


* **双重检查锁定（Double-Checked Locking）**：在 `get_cached_embedding` 与 `get_cached_generation` 中，加锁后会再查一次缓存，避免多个线程同时 miss 后排队重复算同一条结果。
* **全局推理锁 `model_infer_lock**`：串行化对 `model_embed.encode(...)` 与 `model_generate.generate(...)` 的调用，避免单卡/单进程多线程同时压测模型引发显存争抢或线程安全隐患。
* **生成缓存键设计**：`cache_key = (prompt, max_new_tokens, temperature, top_p)`。由于检索到的 `context` 已拼入 `prompt`，且采样超参数也纳入键中，能避免不同上下文或不同采样参数相互污染。

#### 4. 单条 RAG 流水线（Step 3）

`process_single_rag(query, top_k=2, max_new_tokens=80)` 串联完整链路：

1. 获取查询向量（记录 `embed_hit`）。
2. 用 `min(top_k, len(data))` 防止 `k` 超过库容量，执行 `index.search(query_embedding, k)`。
3. 过滤掉无效索引 `-1` 与越界下标，拼接 `context` 和 `prompt`。
4. 调用 `get_cached_generation` 生成回答（记录 `gen_hit`），截取 `outputs[0][input_len:]` 仅解码新增生成的 Token。

#### 5. 串行基线与线程池并发（Step 4 & Step 5）

* `run_queries_sequential` 按顺序逐条执行查询，作为基准耗时。
* `run_queries_parallel` 使用 `ThreadPoolExecutor(max_workers=max_workers)` 提交任务并捕获单条异常，最后计算 `speedup = seq_total / par_total`。
* 在 Step 5 的测试中，由于 `model_infer_lock` 限制了模型实际计算并发度，**缓存未命中时的纯模型计算阶段并不会因线程池而并行加速**；线程池带来的收益主要体现在**缓存命中时的并发吞吐**、**检索/前后处理与 I/O 调度重叠**，以及当底层替换为支持并发/批处理的推理后端时的扩展性。

---

### 运行结果
<img width="1780" height="614" alt="e9aefefb-f569-4ba9-9298-7a77a7ae539c" src="https://github.com/user-attachments/assets/f67c086f-487a-4bb4-a9e8-56fdb07040e5" />

---
### 潜在细节与可改进点

| 维度 | 当前实现特点 | 生产/进阶优化方向 |
| --- | --- | --- |
| **并发瓶颈** | `model_infer_lock` 使两次模型推理互斥 | 若需真正并发推理，可考虑请求批处理（Batching）、多实例/多卡或专用推理引擎 |
| **缓存粒度** | `generate_cache` 以完整 `prompt` 为键 | 若知识库更新，旧 `prompt` 缓存可能返回过期资料，需在知识库变更时清空或带版本号 |
| **提示词格式** | 使用纯文本模板拼接 `资料 / 问题 / 回答` | 指令微调模型（如 Qwen Instruct）通常配合 `tokenizer.apply_chat_template` 效果更稳定 |
| **索引规模** | `IndexFlatIP` 适合中小规模数据精确检索 | 数据量增大后可评估 IVF/HNSW 等近似索引与持久化保存/加载 |
