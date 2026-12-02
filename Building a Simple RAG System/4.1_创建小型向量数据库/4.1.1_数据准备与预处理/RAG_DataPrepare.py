import os
import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. 配置国内 Hugging Face 镜像（防止下载模型卡顿或报错）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Step 1: 数据收集与加载
data = {
    'document_id': [1, 2, 3, 4, 5],
    'text': [
        "糖尿病是一种慢性疾病，需要长期的血糖控制。",
        "高血压患者应注意饮食，避免摄入过多盐分。",
        "心脏病的发病原因与生活方式有密切关系。",
        "癌症的早期筛查对于提高治愈率至关重要。",
        "肥胖是导致多种健康问题的主要原因之一。",
    ]
}
df = pd.DataFrame(data)

# Step 2: 数据清洗与规范化
def clean_text(text: str) -> str:
    text = text.lower()  # 转换为小写
    # 保留中文、英文字母、数字和基本标点
    text = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()  # 去除多余空格
    return text

df['clean_text'] = df['text'].apply(clean_text)

# Step 3: 加载 Dense Embedding 模型
# 注意：像 Sentence-BERT 这类深度模型，直接传入 clean_text 效果最佳，无需额外的空格分词
print("正在加载嵌入模型...")
embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# Step 4: 批量生成向量（Batch Processing）
# 直接传入 List，极大提升 GPU/CPU 利用率
texts_to_encode = df['clean_text'].tolist()
embeddings = embedding_model.encode(
    texts_to_encode,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True  # 归一化向量，便于后续直接使用点积（Inner Product）算余弦相似度
)

# 将生成的二维 NumPy 数组存入 DataFrame（按行映射为列表或保持 ndarray）
df['embedding'] = list(embeddings)

# 展示生成的向量特征
print("\n预处理及向量生成完成：")
for idx, row in df.iterrows():
    print(f"文档 ID: {row['document_id']} | 文本: {row['clean_text'][:12]}... | 向量维度: {len(row['embedding'])}")

# Step 5: 安全持久化存储（推荐使用 Pickle / Parquet 格式，防止向量结构坏掉）
# 方案 A: 保存为 Pickle 格式（原生支持 NumPy 数组）
pickle_filename = "preprocessed_data_with_embeddings.pkl"
df.to_pickle(pickle_filename)
print(f"\n数据已保存至 {pickle_filename} (保留完整向量数据类型)")

# 方案 B（可选）: 如果非要写 CSV，需将向量转为 JSON/字符串（不推荐用于生产）
# df['embedding_str'] = df['embedding'].apply(lambda x: x.tolist())
# df[['document_id', 'clean_text', 'embedding_str']].to_csv("data.csv", index=False)

# 读取测试：验证向量读取后是否依然是 NumPy 数组
loaded_df = pd.read_pickle(pickle_filename)
first_vector = loaded_df.iloc[0]['embedding']
print(f"验证读取: 第一条向量的数据类型为 {type(first_vector)}, 形状为 {first_vector.shape}")
