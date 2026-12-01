NLTK_SpaCy.py代码演示了**自然语言处理（NLP）**中最基础的两类任务：利用 **NLTK** 进行**文本预处理**（分词、去停用词、词形还原），以及利用 **spaCy** 进行**命名实体识别（NER）**。

---

### 一、 第一部分：NLTK 文本预处理

#### 1. 导入库与下载语料资源

```python
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

```

* **核心模块**：`word_tokenize` 用于分词，`stopwords` 提供常见停用词表，`WordNetLemmatizer` 基于 WordNet 词典将词还原为词根原型（lemma）。
* **资源下载**：首次运行需下载 `punkt`（分词规则/模型）、`stopwords`（停用词列表）和 `wordnet`（词典数据）。*(注：较新版本的 NLTK 分词有时还依赖 `punkt_tab`，若报错补充下载即可。)*

#### 2. 文本定义与分词

```python
text = "RAG, or Retrieval-Augmented Generation,\
 is a powerful tool in AI research."
tokens = word_tokenize(text)

```

* 代码末尾的反斜杠 `\` 是 Python 的**续行符**，让长字符串在源码中换行而不改变实际内容。
* `word_tokenize` 会把单词和标点符号拆开（例如逗号 `,` 和句号 `.` 会成为独立 token）。

#### 3. 去除停用词

```python
filtered_tokens = [word for word in tokens
                   if word.lower() not in stopwords.words('english')]

```

* **停用词**：如 `is`、`a`、`or` 等高频但区分度低的词。
* **大小写统一**：`word.lower()` 确保 `Is` 或 `The` 也能被正确匹配过滤。
* **细节提示**：这里没有过滤标点符号，所以 `,` 和 `.` 仍会保留在 `filtered_tokens` 中。

#### 4. 词形还原

```python
lemmatizer = WordNetLemmatizer()
lemmatized_tokens = [lemmatizer.lemmatize(token) for token in filtered_tokens]

```

* 将词还原为字典中的基本形式（例如把复数名词还原为单数）。
* **默认词性参数**：`lemmatizer.lemmatize(token)` 默认按**名词**（`pos='n'`）还原。如果希望准确还原动词（如 `running` -> `run`）或形容词，通常需要传入对应的词性标签（`pos`）。

---

### 二、 第二部分：spaCy 命名实体识别（NER）

#### 1. 加载模型与处理文本

```python
import spacy

nlp = spacy.load("en_core_web_sm")
text = "OpenAI developed the powerful language model GPT-4, which revolutionized AI research."
doc = nlp(text)

```

* `en_core_web_sm` 是 spaCy 的英文小型预训练统计模型，运行速度快，适合轻量级任务与快速验证。
* 调用 `nlp(text)` 后返回 `Doc` 对象，内部会自动完成分词、词性标注、句法分析和实体识别等流水线步骤。

#### 2. 提取命名实体

```python
entities = [(entity.text, entity.label_) for entity in doc.ents]

```

* `doc.ents` 包含识别出的实体跨度（`Span`）。
* `entity.text` 是实体原文文本；`entity.label_` 是实体类别标签（如组织 `ORG`、人名 `PERSON`、地名 `GPE`、日期 `DATE` 等；具体标签取决于模型标注体系）。

---

### 三、 运行结果
<img width="1325" height="174" alt="4c45150e-3ea6-4403-b386-eb9e3de83ec1" src="https://github.com/user-attachments/assets/a1c88fb0-2f8c-4ac8-94bb-75109549f40e" />

---
### 四、 常见细节与改进建议

| 关注点 | 当前代码表现 | 实际项目中的优化方向 |
| --- | --- | --- |
| **性能开销** | 在列表推导式中反复调用 `stopwords.words('english')` | 先存入变量 `stop_words = set(stopwords.words('english'))`，查集合更快 |
| **标点清理** | 标点符号会留在分词和还原结果中 | 结合 `str.isalpha()` 或 `string.punctuation` 过滤无关标点 |
| **词形还原精度** | 未指定词性（默认名词） | 结合词性标注（POS tagging）传入 `pos` 参数提升还原准确度 |
| **变量复用** | 第二段重新给 `text` 赋值覆盖了第一段的 `text` | 建议分开命名（如 `text_prep`、`text_ner`），避免阅读混淆 |
