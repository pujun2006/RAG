import os

# 1. 优先配置国内 Hugging Face 镜像加速，解决网络连接与 401 报错问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import faiss
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

print("正在加载模型...")

# 2. 初始化支持中文的检索与生成模型
# 检索模型：选用 BGE 中文小模型
embedding_model_name = "BAAI/bge-small-zh-v1.5"
embedding_model = SentenceTransformer(embedding_model_name)

# 生成模型：选用 Qwen2.5 中文指令跟随模型
generation_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer_generation = AutoTokenizer.from_pretrained(generation_model_name)
generation_model = AutoModelForCausalLM.from_pretrained(generation_model_name)

# 3. 中文文档数据集
documents = [
    "人工智能是模仿人类智能的技术，可用于自动驾驶、医疗诊断等复杂任务。",
    "机器学习是一种通过数据自动改进性能的技术，广泛应用于金融风控。",
    "深度学习是机器学习的子集，主要通过多层神经网络实现模式识别。",
    "自然语言处理使得计算机能够理解和生成文本，常用于机器翻译与问答系统。",
    "数据科学是一门从数据中提取知识的学科，帮助企业做数据驱动的决策。",
]

# 生成文档向量（开启 L2 归一化）
doc_embeddings = embedding_model.encode(documents, normalize_embeddings=True)

# 使用 FAISS 创建向量索引
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(doc_embeddings)


# 4. 检索模块：基于查询文本返回最相关的上下文
def retrieve_context(query_text, top_k=2):
    query_embedding = embedding_model.encode([query_text], normalize_embeddings=True)
    distances, indices = index.search(query_embedding, top_k)
    return [documents[i] for i in indices[0]]


# 5. 生成模块：基于检索上下文组装标准 Chat Template 并生成回答
def generate_answer(contexts, query):
    context_text = "\n".join([f"- {ctx}" for ctx in contexts])

    # 构造标准的 Chat Message
    messages = [
        {
            "role": "system",
            "content": "你是一个严谨的问答助手。请严格根据提供的背景信息简明扼要地回答问题，不要添加多余废话。",
        },
        {
            "role": "user",
            "content": f"【背景信息】\n{context_text}\n\n【用户问题】\n{query}",
        },
    ]

    # 套用模型专属对话模板
    prompt = tokenizer_generation.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = tokenizer_generation(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"]

    # 生成回答
    with torch.no_grad():
        output_sequences = generation_model.generate(
            input_ids,
            max_new_tokens=100,  # 控制新生成的长度
            temperature=0.3,  # 低温度降低幻觉
            top_p=0.8,
            do_sample=True,
            pad_token_id=tokenizer_generation.eos_token_id,
        )

    # 截取并仅解码新生成的部分（排除输入的 Prompt）
    new_tokens = output_sequences[0][input_ids.shape[-1]:]
    generated_answer = tokenizer_generation.decode(new_tokens, skip_special_tokens=True)
    return generated_answer.strip()


# 6. 完整 RAG 系统协同 Flow
def RAG_system(query):
    print(f"\n[用户问题]: {query}")
    print("=" * 50)

    # Step 1: 检索
    contexts = retrieve_context(query, top_k=2)
    print("[检索到的上下文]:")
    for i, context in enumerate(contexts, 1):
        print(f"  {i}. {context}")
    print("-" * 50)

    # Step 2: 生成
    answer = generate_answer(contexts, query)
    return answer


# 测试查询
query_text = "人工智能的应用有哪些？"
answer = RAG_system(query_text)

print(f"[最终生成的回答]:\n{answer}")
