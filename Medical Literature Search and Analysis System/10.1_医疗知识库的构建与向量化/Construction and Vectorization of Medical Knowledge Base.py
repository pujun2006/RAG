import threading
import time
import faiss
import numpy as np
import pandas as pd
import requests
import torch
from sentence_transformers import SentenceTransformer

# ==============================================================================
# Step 1: 模型与向量提取工具初始化
# ==============================================================================
# 修正 1：改用专业/通用文本嵌入模型 (支持语义检索)
device = "cuda" if torch.cuda.is_available() else "cpu"
model_embed = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)


def generate_embedding(text):
    """提取归一化嵌入向量，方便直接进行相似度计算"""
    embedding = model_embed.encode(
        text, normalize_embeddings=True
    ).astype("float32")
    return embedding


# ==============================================================================
# Step 2: 数据抓取与清洗 (增加 Mock 数据，保证代码可安全直接运行)
# ==============================================================================
def fetch_medical_data(api_url):
    try:
        response = requests.get(api_url, timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        print(f"API 请求失败 ({e})，启用本地 Mock 医学数据演示...")

    # Mock 初始数据
    return [
        {
            "id": "MED-101",
            "title": "Advances in Cancer Immunotherapy",
            "abstract": "Immunotherapy has emerged as a promising method for treating advanced solid tumors.",
            "keywords": ["cancer", "immunotherapy"],
        },
        {
            "id": "MED-102",
            "title": "Machine Learning in Radiology",
            "abstract": "Deep learning models assist radiologists in diagnosing lung nodules from CT scans.",
            "keywords": ["radiology", "AI"],
        },
    ]


def clean_data(raw_data):
    if not raw_data:
        return pd.DataFrame(columns=["id", "title", "abstract", "keywords"])

    cleaned_data = []
    for item in raw_data:
        entry = {
            "id": str(item.get("id", "")),
            "title": str(item.get("title", "")).strip(),
            "abstract": str(item.get("abstract", "")).strip(),
            "keywords": item.get("keywords", []),
        }
        if entry["title"] and entry["abstract"]:
            cleaned_data.append(entry)
    return pd.DataFrame(cleaned_data)


# 初始化加载数据
api_url = "https://example.com/medical-data-api"
raw_data = fetch_medical_data(api_url)
cleaned_df = clean_data(raw_data)

# 修正 2：增加判空机制，防止空数据集导致的索引崩溃
if cleaned_df.empty:
    raise ValueError("未能获取到任何有效的文献数据，请检查 API 或数据源！")

print("【初始清洗后的文献数据】:")
print(cleaned_df[["id", "title"]])

# ==============================================================================
# Step 3: 构建 FAISS 向量数据库与 ID 映射
# ==============================================================================
# 生成向量
embeddings_list = model_embed.encode(
    cleaned_df["abstract"].tolist(), normalize_embeddings=True
).astype("float32")
cleaned_df["embedding"] = list(embeddings_list)

# 创建 FAISS 内积 (余弦相似度) 索引
embedding_dim = embeddings_list.shape[1]
index = faiss.IndexFlatIP(embedding_dim)
index.add(embeddings_list)

# 全局 ID 映射字典与锁（保障多线程同步更新安全）
id_to_index = dict(zip(range(len(cleaned_df)), cleaned_df["id"]))
db_lock = threading.Lock()

print(f"\nFAISS 索引创建完成。当前向量总数: {index.ntotal}")


# ==============================================================================
# Step 4: 相似文档检索函数
# ==============================================================================
def search_similar_documents(query, top_k=5):
    query_embedding = (
        generate_embedding([query]).reshape(1, -1).astype("float32")
    )

    with db_lock:
        top_k = min(top_k, index.ntotal)
        distances, indices = index.search(query_embedding, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(cleaned_df):
                doc_row = cleaned_df.iloc[idx]
                results.append({
                    "id": id_to_index.get(idx, doc_row["id"]),
                    "similarity_score": float(dist),
                    "title": doc_row["title"],
                    "abstract": doc_row["abstract"],
                })
    return results


# 测试查询
query = "cancer treatment methods"
results = search_similar_documents(query, top_k=2)

print("\n【初始测试查询结果】:")
for i, res in enumerate(results, 1):
    print(f"\nResult {i}: [Score: {res['similarity_score']:.4f}]")
    print("ID:", res["id"])
    print("Title:", res["title"])


# ==============================================================================
# Step 5: 修复定时更新逻辑 (多线程非阻塞 + DataFrame 同步追加)
# ==============================================================================
def update_knowledge_base_worker(api_url, interval=10):
    """后台异步更新线程函数"""
    global cleaned_df, index

    while True:
        time.sleep(interval)
        print("\n[后台任务] 正在检查并抓取新医学数据...")

        # 模拟抓取到增量文献
        new_raw_data = [
            {
                "id": f"MED-NEW-{int(time.time())}",
                "title": "Targeted Therapy Approaches in Cancer",
                "abstract": "Small molecule inhibitors and antibody-drug conjugates represent novel cancer treatment methods.",
                "keywords": ["targeted therapy", "oncology"],
            }
        ]

        new_df = clean_data(new_raw_data)
        if not new_df.empty:
            new_embeddings = model_embed.encode(
                new_df["abstract"].tolist(), normalize_embeddings=True
            ).astype("float32")
            new_df["embedding"] = list(new_embeddings)

            # 使用线程锁加锁更新全局变量
            with db_lock:
                start_idx = index.ntotal
                index.add(new_embeddings)

                # 修正 3：必须将新数据同步追加合并回全局 cleaned_df，防止 iloc[idx] 越界崩溃！
                cleaned_df = pd.concat(
                    [cleaned_df, new_df], ignore_index=True
                )

                # 更新 ID 映射
                for offset, doc_id in enumerate(new_df["id"]):
                    id_to_index[start_idx + offset] = doc_id

                print(
                    f"[后台任务] 知识库更新成功！增量添加 {len(new_df)} 条，当前向量总数: {index.ntotal}"
                )


# 启动后台线程执行定时更新（不阻塞当前主程序）
updater_thread = threading.Thread(
    target=update_knowledge_base_worker, args=(api_url, 5), daemon=True
)
updater_thread.start()

# 等待后台任务触发一次增量更新
print("\n主线程等待后台任务更新知识库...")
time.sleep(6)

# 再次测试查询新插入的数据
print("\n【更新后再次查询新文献】:")
updated_results = search_similar_documents("targeted cancer treatment", top_k=2)
for i, res in enumerate(updated_results, 1):
    print(f"\nResult {i}: [Score: {res['similarity_score']:.4f}]")
    print("ID:", res["id"])
    print("Title:", res["title"])
