vector_retrieval.py代码实现了一个**基于三维向量空间的简易向量检索（Vector Search）原型**，涵盖了从构造向量数据、计算两种常见相似性（欧氏距离与余弦相似度）、Top-K 排序检索，到使用 Matplotlib 绘制三维散点图的完整流程。

---

### 一、 核心功能与流程概览

| 阶段 | 核心作用 | 关键实现 |
| --- | --- | --- |
| **Step 1：构造数据集** | 模拟 5 条文本的 3 维嵌入向量，并绑定 `text_id` | `np.array` + `pd.DataFrame` |
| **Step 2：相似性度量** | 封装欧氏距离与余弦相似度计算接口 | `euclidean_distances`、`cosine_similarity` |
| **Step 3：检索与排序** | 根据度量规则排序并截取前 `top_k` 条结果 | `np.argsort` 升序/降序索引 |
| **Step 4：示例检索** | 用 `query_vector` 查询并打印 Top-3 结果 | 调用 `search_by_similarity` |
| **Step 5：三维可视化** | 在 3D 空间展示样本点、查询点及文本标签 | `mpl_toolkits.mplot3d.Axes3D` |

---

### 二、 分步代码详解

#### 1. 依赖导入与后端配置

```python
import matplotlib
matplotlib.use('TkAgg')  # 强制指定使用系统的 Tk 窗口渲染后端

```

* `numpy` 与 `pandas` 用于矩阵和表格处理；`scikit-learn` 提供现成的距离与相似度计算函数。
* `matplotlib.use('TkAgg')` 用于显式指定 GUI 弹窗后端，避免部分无桌面环境或 IDE 中因默认后端不兼容而无法弹出 3D 窗口。

#### 2. 构造示例向量数据集（Step 1）

* `data_vectors` 是一个 `(5, 3)` 的二维数组，代表 5 个 3 维向量（真实 RAG 或语义检索中常见几百到几千维，此处降为 3 维方便直观理解与画图）。
* `df` 将三个维度命名为 `dim1`、`dim2`、`dim3`，并加上 `text1` 到 `text5` 作为标识。

#### 3. 相似性度量函数（Step 2）

* **`euclidean_similarity`（欧氏距离）**：衡量两点在空间中的直线距离。注意函数传入的是 `[query_vector]`（二维形状 `(1, 3)`），`scikit-learn` 返回 `(1, 5)` 的距离矩阵，因此用 `[0]` 取出长度为 `5` 的一维数组。**距离越小，空间位置越近。**
* **`cosine_similarity_score`（余弦相似度）**：衡量两个向量夹角的余弦值（范围通常在 $[-1, 1]$，非负向量在 $[0, 1]$），更关注**方向一致性**而非绝对长度。同样用 `[0]` 取出长度为 `5` 的一维数组。**相似度越大，方向越接近。**

#### 4. Top-K 检索函数（Step 3）

`search_by_similarity(query_vector, data_vectors, metric='euclidean', top_k=3)` 是检索核心：

* **排序方向不同**：
* 当 `metric == 'euclidean'` 时，使用 `np.argsort(distances)[:top_k]` **升序**取最小值下标。
* 当 `metric == 'cosine'` 时，使用 `np.argsort(-scores)[:top_k]`（对分数取负号实现**降序**）取最大值下标。


* **结果组装**：遍历 `sorted_indices`，通过 `df.iloc[idx]['text_id']` 映射回文本 ID，并返回 `(text_id, 指标值)` 列表。

#### 5. 执行检索与三维可视化（Step 4 & Step 5）

* 以 `query_vector = [0.45, 0.25, 0.15]` 为例，由于它与 `text1`（`[0.5, 0.2, 0.1]`）在坐标和方向上都很接近，`text1` 在两种指标下都会排在靠前位置。
* Step 5 通过 `ax.scatter` 分别绘制蓝色的数据向量和较大的红色查询向量（`s=100`），再用 `ax.text` 在每个样本点旁标出 `text_id`。

---

### 三、 运行结果
<img width="769" height="598" alt="938b76a0-7b68-4820-be7d-3b5716c2b0e0" src="https://github.com/user-attachments/assets/38b9615d-540b-439f-9c05-b9acb7d6c64d" />

---
### 四、 潜在问题与改进建议

1. **函数内部依赖全局 `df**`：
`search_by_similarity` 直接读取了外部变量 `df.iloc[idx]['text_id']`。如果后续更换数据集或把函数拆到其他模块，容易报错或取错标签。建议将 `text_ids`（或 `df`）作为参数显式传入函数。
2. **余弦相似度函数命名易混淆**：
`cosine_similarity_score` 返回的是**相似度**（越大越近），而 `euclidean_similarity` 返回的却是**距离**（越小越近）。在工程实践中，建议统一语义或明确命名（如 `calc_euclidean_distance` 与 `calc_cosine_similarity`）。
3. **中文字体显示乱码**：
`plt.title("向量空间中的数据点和查询向量")` 包含中文，部分系统默认字体可能显示为方框，需额外配置中文字体（如 `SimHei` 或系统可用字体）。
4. **重复导入与大规模检索扩展**：
Step 5 末尾再次导入了 `plt` 和 `Axes3D`，属于冗余导入；此外，当向量规模变大、维度升高时，暴力计算全量距离会变慢，通常会改用向量索引库（如 FAISS、HNSW）或提前对向量做 L2 归一化。
