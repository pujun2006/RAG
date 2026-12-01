FeatureExtraction_similarityCalculation.py代码演示了一个经典的**基于向量相似度的问答匹配（检索）系统**的核心原理（常见于智能客服、知识库检索或 RAG 系统的召回阶段）。

整体逻辑是：将文本转化为数字向量后，通过计算**余弦相似度**，找出与每个“用户问题”在语义空间上最接近的“数据库回答”。

---

### 1. 数据准备：文本的向量表示

```python
import numpy as np

# 模拟用户问题向量 (3个问题，每个问题由3维向量表示)
user_questions = np.array([
    [0.1, 0.8, 0.5],
    [0.7, 0.3, 0.6],
    [0.4, 0.4, 0.7]
])

# 模拟数据库回答向量 (3个回答，同样是3维向量)
db_answers = np.array([
    [0.2, 0.9, 0.4],
    [0.8, 0.1, 0.5],
    [0.5, 0.5, 0.5]
])

```

* **业务含义**：在实际应用中，这些数字是由 Embedding 模型（如 OpenAI Embeddings、BERT 等）将句子转换而来的特征向量（通常有几百上千维，这里简化为 3 维）。
* **数据结构**：两个变量都是形状为 `(3, 3)` 的 NumPy 二维数组，每一行代表一条独立的文本向量。

---

### 2. 核心算法：余弦相似度计算

```python
def cosine_similarity(v1, v2):
    dot_product = np.dot(v1, v2)      # 计算两个向量的点积（分子）
    norm_v1 = np.linalg.norm(v1)      # 计算向量 v1 的 L2 范数（模长）
    norm_v2 = np.linalg.norm(v2)      # 计算向量 v2 的 L2 范数（模长）
    return dot_product / (norm_v1 * norm_v2)

```

* **数学公式**：
$$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\Vert{}A\Vert{} \Vert{}B\Vert{}}$$


* **核心作用**：衡量两个向量在空间中**方向的一致性**，而非绝对长度。取值范围在 `[-1, 1]` 之间（在语义向量中通常为 `[0, 1]`），**越接近 1 表示语义越相似**。

---

### 3. 批量匹配：构建相似度矩阵

```python
# 初始化一个 3x3 的全零矩阵，用来存放两两匹配的得分
similarity_matrix = np.zeros((user_questions.shape[0], db_answers.shape[0]))

# 双重循环遍历所有组合
for i in range(user_questions.shape[0]):      # 遍历每一个用户问题
    for j in range(db_answers.shape[0]):      # 遍历每一个数据库回答
        similarity_matrix[i, j] = cosine_similarity(user_questions[i], db_answers[j])

```

* **矩阵含义**：`similarity_matrix[i, j]` 代表**第 `i` 个用户问题**与**第 `j` 个数据库回答**的相似度得分。
* **计算结果示例**：
```text
[[0.986  0.483  0.854]   <-- 问题1 与 回答1, 2, 3 的相似度
 [0.649  0.961  0.869]   <-- 问题2 与 回答1, 2, 3 的相似度
 [0.771  0.785  0.953]]  <-- 问题3 与 回答1, 2, 3 的相似度

```



---

### 4. 结果提取：寻找最佳匹配

```python
# 沿着横向（axis=1，即每一行）找出最大值的下标索引
most_similar_answers = np.argmax(similarity_matrix, axis=1)

# 格式化输出匹配结果
for idx, answer_idx in enumerate(most_similar_answers):
    print(f"用户问题 {idx+1} 最相似的回答索引为: {answer_idx}")

```

* **`np.argmax(..., axis=1)`**：对相似度矩阵的**每一行**求最大值所在的位置（注意 Python 索引从 `0` 开始）。
* 第 1 行最大值在索引 `0`（得分 `0.986`）
* 第 2 行最大值在索引 `1`（得分 `0.961`）
* 第 3 行最大值在索引 `2`（得分 `0.953`）


* **最终输出**：
* 用户问题 1 最相似的回答索引为: `0`（对应数据库第 1 条回答）
* 用户问题 2 最相似的回答索引为: `1`（对应数据库第 2 条回答）
* 用户问题 3 最相似的回答索引为: `2`（对应数据库第 3 条回答）

<img width="468" height="194" alt="633d9729-061d-439c-8ef3-ce46c1a1014b" src="https://github.com/user-attachments/assets/39ee1994-8710-4ffc-88f8-f20add947ccd" />


---

### 进阶优化建议（向量化计算）

上述代码为了便于理解使用了双层 `for` 循环。在真实生产环境中，面对成千上万条数据时，通常会利用 NumPy 的矩阵乘法（向量化运算）一次性算出结果，运行速度可提升数十至数百倍：

```python
# 1. 对所有向量按行进行 L2 归一化（使每个向量的模长变为 1）
q_norm = user_questions / np.linalg.norm(user_questions, axis=1, keepdims=True)
a_norm = db_answers / np.linalg.norm(db_answers, axis=1, keepdims=True)

# 2. 归一化后，向量的点积（矩阵乘法）直接等于余弦相似度
similarity_matrix = np.dot(q_norm, a_norm.T)

```
