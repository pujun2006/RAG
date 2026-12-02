import os
import pickle
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# 1. 配置国内 Hugging Face 镜像（防止下载模型卡顿或超时）
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# Step 1: 加载预处理后的数据（更改为读取 .pkl 文件）
input_file = "preprocessed_data_with_embeddings.pkl"

# 增加对文件存在性的容错处理，并读取 pkl
if not os.path.exists(input_file):
    # 如果没有上游 pkl，此处创建一个演示 DataFrame 模拟输入
    df = pd.DataFrame({
        'document_id': [1, 2, 3],
        'clean_text': [
            "糖尿病是一种慢性疾病，需要长期的血糖控制。",
            "高血压患者应注意饮食，避免摄入过多盐分。",
            "心脏病的发病原因与生活方式有密切关系。"
        ]
    })
else:
    df = pd.read_pickle(input_file)

# 对缺失值 (NaN) 做容错处理，将其填充为空字符串
df['clean_text'] = df['clean_text'].fillna('')

print("加载的预处理数据示例：")
print(df.head())

# Step 2: 初始化嵌入模型
embedding_model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embedding_model = SentenceTransformer(embedding_model_name)

# Step 3: 批量生成嵌入向量（Batch Processing 优化）
# 摒弃 apply 循环，直接传入文本列表，利用 batch_size 极大提升 GPU/CPU 并行效率
print("\n正在批量生成向量...")
embeddings = embedding_model.encode(
    df['clean_text'].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True  # 开启归一化，方便后续直接计算余弦相似度
)

# Step 4: 将嵌入保存为独立的 Pickle 文件
output_embeddings_pkl = "text_embeddings.pkl"
with open(output_embeddings_pkl, "wb") as f:
    pickle.dump(embeddings, f)

print(f"\n嵌入向量已成功以纯向量格式保存至 {output_embeddings_pkl}")

# Step 5: 存储【原始数据 + 向量】结合信息（更改为保存 .pkl 文件，绝不使用 CSV）
df['embedding_vector'] = list(embeddings)

output_combined_pkl = "text_data_with_embeddings.pkl"
df.to_pickle(output_combined_pkl)

print(f"数据（包含文本与向量）已成功完美保存至 {output_combined_pkl}")

# Step 6: 验证嵌入数据的读取
print("\n正在验证读取保存的 .pkl 文件...")

# 验证 1: 读取纯向量 pkl
with open(output_embeddings_pkl, "rb") as f:
    loaded_embeddings = pickle.load(f)
print(f"-> [纯向量 pkl 验证] 成功加载，数据类型: {type(loaded_embeddings)}, 形状/数量: {np.array(loaded_embeddings).shape}")

# 验证 2: 读取结合数据 pkl
loaded_df = pd.read_pickle(output_combined_pkl)
first_vec = loaded_df.iloc[0]['embedding_vector']
print(f"-> [结合数据 pkl 验证] 提取第 1 条向量成功，数据类型: {type(first_vec)}, 维度: {len(first_vec)}")
