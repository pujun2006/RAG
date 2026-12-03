import re
import numpy as np
import pandas as pd
import torch
import faiss
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

# 自动选择计算设备 (支持 GPU 或 CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"正在使用计算设备: {device}")


# ==========================================
# 1. 数据清洗与标准化模块
# ==========================================
def clean_and_standardize_law_data(df: pd.DataFrame) -> pd.DataFrame:
    """清理并标准化法律法规 DataFrame"""
    # 1. 去重
    df = df.drop_duplicates().copy()

    # 2. 缺失值处理
    df = df.dropna(subset=['title', 'regulation_text']).reset_index(drop=True)

    # 3. 文本规范化：去除多余空格与非法空白符
    df['cleaned_text'] = df['regulation_text'].apply(
        lambda x: re.sub(r'\s+', ' ', str(x)).strip()
    )

    return df


# ==========================================
# 2. 中文向量化与 FAISS 索引构建模块
# ==========================================
class ChineseLegalVectorizer:
    def __init__(self, model_name="BAAI/bge-small-zh-v1.5"):
        """使用高质量中文向量模型"""
        print(f"正在加载向量模型: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def encode(self, texts: list) -> np.ndarray:
        """将文本列表转化为 (N, Dim) 形状的 float32 矩阵"""
        vectors = []
        for text in texts:
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            ).to(device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                # 使用 [CLS] 向量作为文本句向量表示
                cls_vec = outputs.last_hidden_state[:, 0, :].cpu().numpy().squeeze()
                vectors.append(cls_vec)

        # 确保返回 (N, Dim) 且类型为 float32 的 2D 矩阵 (修复 FAISS 维度 Bug)
        return np.array(vectors, dtype=np.float32)


class LegalFaissIndex:
    def __init__(self, dim=512):
        # 使用 L2 欧氏距离索引
        self.index = faiss.IndexFlatL2(dim)

    def add_vectors(self, vectors: np.ndarray):
        if vectors.ndim != 2:
            raise ValueError(f"向量维度必须为 2D 矩阵 (N, Dim)，当前为: {vectors.shape}")
        self.index.add(vectors)

    def search(self, query_vector: np.ndarray, k=1):
        """检索最相似的 Top-K 条目"""
        distances, indices = self.index.search(query_vector, k)
        return distances, indices


# ==========================================
# 3. 中文 RAG 法律问答生成模块 (基于 Qwen2.5)
# ==========================================
class ChineseLegalRAGSystem:
    def __init__(self, vectorizer, faiss_index, documents, gen_model_name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.vectorizer = vectorizer
        self.faiss_index = faiss_index
        self.documents = documents  # 原始法条列表

        print(f"正在加载中文生成模型: {gen_model_name}...")
        self.gen_tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
        self.gen_model = AutoModelForCausalLM.from_pretrained(
            gen_model_name,
            torch_dtype="auto",
            device_map="auto"
        )

    def answer_query(self, query: str) -> str:
        # 1. 向量化查询文本
        query_vec = self.vectorizer.encode([query])

        # 2. FAISS 检索相关法条 (这里检索相关度最高的 Top-1)
        distances, indices = self.faiss_index.search(query_vec, k=1)

        retrieved_texts = []
        for idx in indices[0]:
            if idx < len(self.documents):
                retrieved_texts.append(self.documents[idx])

        context = "\n".join(retrieved_texts)

        # 3. 构建符合 Qwen 格式的对话指令消息
        messages = [
            {
                "role": "system",
                "content": "你是一个严谨且专业的中文法律助手。请严格根据参考背景知识回答用户的问题。如果背景知识中没有提到相关信息，请明确回答不知道。"
            },
            {
                "role": "user",
                "content": f"参考背景知识：\n{context}\n\n用户问题：{query}"
            }
        ]

        # 4. 格式化 Prompt 输入
        prompt_text = self.gen_tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        model_inputs = self.gen_tokenizer([prompt_text], return_tensors="pt").to(self.gen_model.device)

        # 5. 模型生成回答
        with torch.no_grad():
            generated_ids = self.gen_model.generate(
                **model_inputs,
                max_new_tokens=150,
                temperature=0.3,  # 较低温度减少胡言乱语与随机性
                do_sample=True
            )

        # 截取新生成的回答部分（去掉输入 prompt 部分）
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.gen_tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response, context


# ==========================================
# 4. 主程序运行测试
# ==========================================
if __name__ == "__main__":
    # 示例模拟法规数据
    raw_data = pd.DataFrame({
        'title': ['民法典第123条', '刑法第264条'],
        'regulation_text': [
            '民事主体依法享有物权、债权、知识产权等民事权利。',
            '盗窃公私财物，数额较大的，处三年以下有期徒刑。'
        ]
    })

    # 步骤一：数据清洗
    df_clean = clean_and_standardize_law_data(raw_data)
    law_articles = df_clean['cleaned_text'].tolist()

    # 步骤二：构建向量与 FAISS 索引
    vectorizer = ChineseLegalVectorizer("BAAI/bge-small-zh-v1.5")
    vectors = vectorizer.encode(law_articles)

    faiss_db = LegalFaissIndex(dim=vectors.shape[1])
    faiss_db.add_vectors(vectors)

    # 步骤三：初始化 RAG 系统并提问
    rag = ChineseLegalRAGSystem(vectorizer, faiss_db, law_articles)

    user_query = "知识产权属于什么权利？"
    answer, retrieved_context = rag.answer_query(user_query)

    print("\n" + "=" * 40)
    print(f"用户查询: {user_query}")
    print(f"检索获得的背景知识:\n{retrieved_context}")
    print("-" * 40)
    print(f"系统生成的正确回答:\n{answer}")
    print("=" * 40)
