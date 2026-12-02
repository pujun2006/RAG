persistence.py代码将上一轮的中文文本嵌入提取流程与 **NumPy 本地持久化（`.npy`）** 结合起来，完整演示了“文本编码 → 向量落盘 → 离线读取验证”这一语义检索/RAG 预处理中的常见步骤：

* **Step 1（`generate_embeddings`）**：加载 `bert-base-chinese` 对批量中文文本做前向推理，并通过带 `attention_mask` 的 Mean Pooling 生成句向量（默认输出 `float32` 的 NumPy 数组）。
* **Step 2（`np.save`）**：将形状为 `(4, 768)` 的嵌入矩阵保存为本地二进制文件 `text_embeddings.npy`，避免重复推理。
* **Step 3（`np.load`）**：从磁盘重新加载 `text_embeddings.npy`，校验数组形状与数值切片是否完整一致。

---

### 一、 Step 1：批量嵌入生成与带掩码均值池化

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

```

* **运行设备判定**：自动检测是否存在可用 GPU（`cuda`）；若没有则使用 `cpu`。

```python
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)

inputs = tokenizer(
    texts, return_tensors="pt", truncation=True, padding=True
).to(device)

```

* **分词与批处理对齐**：一次性将 `texts` 列表编码为 PyTorch 张量（`return_tensors="pt"`），通过 `padding=True` 将批次内较短文本补齐到最长序列，并通过 `truncation=True` 防止超出模型最大长度限制。

```python
with torch.no_grad():
    outputs = model(**inputs)

    mask = inputs["attention_mask"].unsqueeze(-1)
    token_embeddings = outputs.last_hidden_state
    sum_embeddings = torch.sum(token_embeddings * mask, dim=1)
    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
    mean_pooled = sum_embeddings / sum_mask

return mean_pooled.cpu().numpy()

```

* **带掩码的 Mean Pooling 细节**：
* `outputs.last_hidden_state` 形状为 `(batch_size, seq_len, hidden_size)`（`bert-base-chinese` 的 `hidden_size` 为 `768`）。
* `inputs["attention_mask"]` 原始形状为 `(batch_size, seq_len)`，有效 token 为 `1`，padding 为 `0`；`.unsqueeze(-1)` 扩展为 `(batch_size, seq_len, 1)` 后与 `token_embeddings` 相乘，屏蔽 padding 位置的特征。
* 在 `dim=1`（序列维度）上求和后，除以每条样本有效 token 的数量（`torch.clamp(..., min=1e-9)` 避免除零）。
* 最后调用 `.cpu().numpy()` 将张量转回 CPU 上的 NumPy 数组，方便后续保存或直接送入 FAISS 索引。



---

### 二、 Step 2 与 Step 3：`.npy` 持久化存储与读取校验

```python
embeddings = generate_embeddings(texts, model_name="bert-base-chinese")

np.save("text_embeddings.npy", embeddings)
print(f"嵌入已保存至 'text_embeddings.npy' 文件，形状为: {embeddings.shape}")

loaded_embeddings = np.load("text_embeddings.npy")
print(f"\n已成功加载嵌入，数组形状: {loaded_embeddings.shape}")
print("前两条向量的前 5 个维度示例：")
print(loaded_embeddings[:2, :5])

```

* **`np.save("text_embeddings.npy", embeddings)`**：
* 将 NumPy 数组以紧凑的二进制格式写入 `text_embeddings.npy`（若文件名不含 `.npy` 后缀，`np.save` 也会自动补全），完整保留数组的 `shape` 与 `dtype`（通常为 `float32`）。
* 在实际项目中，把离线算好的向量落盘，后续构建 FAISS 索引或做批量检索时可直接读取，无需每次重新跑 Transformer 推理。


* **`np.load("text_embeddings.npy")`**：
* 从磁盘反序列化出数组；示例打印 `loaded_embeddings.shape`（预期为 `(4, 768)`）以及 `loaded_embeddings[:2, :5]`（前 2 条向量的前 5 维数值），用于快速验证读写是否成功。



---

### 三、 运行结果
<img width="699" height="170" alt="b7d77711-b88c-4d7a-b8fb-3b91d66dc265" src="https://github.com/user-attachments/assets/73c3ce0e-a0c5-410d-a390-81af643e1db5" />

---
### 四、 工程实践与常见注意点

1. **向量与原文/ID 的对应关系**：`.npy` 文件只保存纯数值矩阵，不保存原始文本或业务 ID。落盘时务必保证**行号顺序**固定，或额外保存一份对应的文本列表/元数据映射（如 JSON/Parquet/SQLite），否则检索出索引后无法还原对应文本。
2. **数据量较大时的存储与加载**：4 条向量仅占约 `4 × 768 × 4 bytes ≈ 12 KB`；当向量达到数十万甚至数百万条时，单个大 `.npy` 文件会占用较多内存，可考虑分批保存、使用内存映射（`np.load(..., mmap_mode="r")`）或直接存入 FAISS 索引文件（`faiss.write_index` / `faiss.read_index`）。
3. **跨环境与模型一致性**：加载 `.npy` 做相似度计算或向量检索时，查询向量必须由**同一模型**生成；同时注意此处使用的是原生 `bert-base-chinese` 池化向量，若后续追求更强的语义检索效果，可替换为句向量/检索专用嵌入模型并视需要做归一化。
