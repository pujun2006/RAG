import faiss
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer

# ========== 1. 初始化模型与分词器 ==========
print("正在加载模型...")
# 建议：生成模型使用 GPT-2，特征提取使用专用的 MiniLM/BGE 向量模型
gen_tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
gen_model = GPT2LMHeadModel.from_pretrained("gpt2")

# 设置 GPT-2 的 pad_token
gen_tokenizer.pad_token = gen_tokenizer.eos_token


# ========== 2. 全局文档库与 FAISS 索引构建 (仅初始化时运行一次) ==========
def load_and_prepare_knowledge_base():
    documents = [
        {
            "title": "Cancer Immunotherapy Advancements",
            "abstract": "Recent studies focus on T-cell therapy and checkpoint inhibitors for solid tumors.",
        },
        {
            "title": "Diabetes Management Strategies",
            "abstract": "Modern diabetes management relies on continuous glucose monitoring and GLP-1 receptor agonists.",
        },
        {
            "title": "Cardiovascular Therapeutics",
            "abstract": "Novel anticoagulant medications significantly reduce stroke risks in hypertension patients.",
        },
    ]

    # 生成简易向量 (使用 GPT-2 隐层修正版提取)
    embeddings = []
    for doc in documents:
        text = f"{doc['title']} {doc['abstract']}"
        inputs = gen_tokenizer(
            text, return_tensors="pt", max_length=512, truncation=True
        )
        with torch.no_grad():
            outputs = gen_model(**inputs, output_hidden_states=True)
            # 正确提取最后一层隐状态的平均值作为向量
            emb = outputs.hidden_states[-1].mean(dim=1).numpy()
            embeddings.append(emb)

    embeddings = np.vstack(embeddings).astype("float32")

    # 构建 FAISS 索引
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    return documents, index


# 初始化一次全局索引
GLOBAL_DOCS, GLOBAL_INDEX = load_and_prepare_knowledge_base()
print("知识库与 FAISS 索引构建完成！")


# ========== 3. 检索与生成模块 ==========
def search_documents(query, top_k=2):
    """检索模块"""
    inputs = gen_tokenizer(
        query, return_tensors="pt", max_length=512, truncation=True
    )
    with torch.no_grad():
        outputs = gen_model(**inputs, output_hidden_states=True)
        query_emb = outputs.hidden_states[-1].mean(dim=1).numpy().astype("float32")

    distances, indices = GLOBAL_INDEX.search(query_emb, top_k)
    retrieved_docs = [GLOBAL_DOCS[i] for i in indices[0] if i < len(GLOBAL_DOCS)]
    return retrieved_docs


def generate_response(query, retrieved_docs):
    """生成模块 (已修复参数冲突)"""
    context = " ".join(
        [
            f"Title: {d['title']}. Abstract: {d['abstract']}"
            for d in retrieved_docs
        ]
    )
    prompt = (
        f"Context: {context}\n"
        f"Question: {query}\n"
        f"Provide a professional medical answer based on the context above:\nAnswer:"
    )

    inputs = gen_tokenizer(
        prompt, return_tensors="pt", max_length=1024, truncation=True
    )

    # 修正 generate 参数，避免 beam search 与 sampling 冲突
    outputs = gen_model.generate(
        inputs["input_ids"],
        max_new_tokens=100,
        do_sample=True,  # 显式指定采样
        temperature=0.7,
        top_p=0.9,
        no_repeat_ngram_size=2,
        pad_token_id=gen_tokenizer.eos_token_id,
    )

    # 仅截取新生成的文本部分
    full_text = gen_tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = full_text[len(prompt) :].strip()
    return response


def answer_medical_query(query):
    retrieved_docs = search_documents(query)
    answer = generate_response(query, retrieved_docs)
    return answer


# ========== 4. 测试 (使用英文 Query) ==========
if __name__ == "__main__":
    test_queries = [
        "What are the latest advancements in cancer immunotherapy?",
        "How to manage blood sugar in diabetes?",
    ]

    for q in test_queries:
        print(f"\nQuery: {q}")
        ans = answer_medical_query(q)
        print(f"Generated Answer:\n{ans}")
        print("-" * 50)
