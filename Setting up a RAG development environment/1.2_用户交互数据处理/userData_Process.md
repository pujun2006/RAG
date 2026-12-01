userData_Process.py代码使用 **pandas** 对一份模拟的 RAG / 问答系统用户交互数据进行清洗、特征构造与聚合统计。整体流程是：**创建数据 → 去重 → 填补缺失值 → 新增特征列 → 分组聚合并回填**。

---

### 一、 模拟数据构造与去重

```python
df = pd.DataFrame(data)
df = df.drop_duplicates()

```

* **`pd.DataFrame(data)`**：将字典转为二维表格。原始有 6 行，其中索引 `0` 和索引 `4` 的 `user_id`、`question`、`response_time` 完全一致（都是 `101`、`"What is AI?"`、`3.4`）。
* **`df.drop_duplicates()`**：默认按所有列判断是否重复，保留首次出现的行并丢弃完全重复的行（索引 `4` 被移除，剩余 5 行）。注意：若业务上只需按 `(user_id, question)` 去重，应显式传入 `subset=["user_id", "question"]`。

---

### 二、 缺失值处理

```python
df["question"].fillna("No question provided", inplace=True)
df["response_time"].fillna(df["response_time"].mean(), inplace=True)

```

* **文本缺失填充**：索引 `3` 的 `question` 为 `None`，填充为固定占位字符串 `"No question provided"`，避免后续计算字符串长度时报错。
* **数值缺失填充**：索引 `5` 的 `response_time` 为 `None`，用当前列非空值的均值填充。
* 去重后非空响应时间为 `[3.4, 2.2, 5.6, 3.1]`，均值为 `(3.4 + 2.2 + 5.6 + 3.1) / 4 = 3.575`。


* **版本提示**：在较新的 pandas 版本中，链式赋值结合 `inplace=True` 可能触发 `ChainedAssignmentError` 或 `FutureWarning`。更推荐的写法是直接重新赋值：
```python
df["question"] = df["question"].fillna("No question provided")
df["response_time"] = df["response_time"].fillna(df["response_time"].mean())

```



---

### 三、 特征工程：计算问题长度

```python
df["question_length"] = df["question"].apply(len)

```

* 对 `question` 列的每个字符串调用 Python 内置 `len()` 函数，统计字符数并写入新列 `question_length`。
* 因为前面已将 `None` 替换为 `"No question provided"`（长度为 20），这一步不会因为 `NoneType` 抛出 `TypeError`。如果数据量较大，使用向量化写法 `df["question"].str.len()` 通常比 `.apply(len)` 更高效。

---

### 四、 分组统计与表合并

```python
user_avg_time = df.groupby("user_id")["response_time"].mean().reset_index()
user_avg_time.columns = ["user_id", "avg_response_time"]

df = pd.merge(df, user_avg_time, on="user_id", how="left")

```

* **`groupby("user_id")["response_time"].mean()`**：按 `user_id` 分组计算每位用户的平均响应时间。
* 用户 `101` 只有 1 条去重记录（`3.4`），均值为 `3.4`。
* 用户 `105` 唯一一条记录的 `response_time` 已被均值填充为 `3.575`，因此其平均响应时间为 `3.575`（若希望在统计用户均值前排除插补值，需在 `fillna` 之前先计算原始均值）。


* **`.reset_index()`**：将分组键 `user_id` 从索引恢复为普通列，便于后续合并；随后将均值列重命名为 `avg_response_time`。
* **`pd.merge(..., how="left")`**：以当前 `df` 为左表，按 `user_id` 左连接 `user_avg_time`，把每位用户的平均响应时间广播回每一条交互记录旁边，方便后续做“单次响应时间与个人平均响应时间的对比分析”。

---

### 五、 运行结果

<img width="830" height="745" alt="bcc67db8-d150-4d7b-bcd1-a0c23a89b015" src="https://github.com/user-attachments/assets/2f461a86-bf72-479d-be73-25e69ecc679a" />
