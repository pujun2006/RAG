from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import faiss
import torch

# 1. 加载适合中文的生成模型与分词器（替换原来的纯英文 GPT-2）
gen_model_name = "uer/gpt2-chinese-cluecorpussmall"
tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
model = AutoModelForCausalLM.from_pretrained(gen_model_name)

# 显式设置 pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 2. 加载专门的中文语义嵌入模型（比 TF-IDF 检索精准度高得多）
embed_model = SentenceTransformer('shibing624/text2vec-base-chinese')

# 示例文档集合
documents = [
    "人工智能是通过模拟人类智能来完成特定任务的技术。",
    "机器学习是人工智能的一个子领域，主要关注通过数据训练模型。",
    "深度学习是一种利用神经网络进行数据处理的机器学习方法。",
    "自然语言处理使得计算机能够理解和生成人类语言。"
]

# 3. 使用语义嵌入将文档转换为向量并插入 FAISS
doc_embeddings = embed_model.encode(documents, normalize_embeddings=True)
dimension = doc_embeddings.shape[1]

# 使用余弦相似度（或内积 IndexFlatIP）配合归一化向量进行检索
index = faiss.IndexFlatIP(dimension)
index.add(doc_embeddings.astype('float32'))


def retrieve_document(query, top_k=1):
    """
    检索与查询最相关的文档
    """
    query_vector = embed_model.encode([query], normalize_embeddings=True).astype('float32')
    _, indices = index.search(query_vector, top_k)
    retrieved_docs = [documents[i] for i in indices[0]]
    return retrieved_docs


def generate_response(query):
    """
    结合检索结果与中文大模型生成回答
    """
    # 1. 检索与 query 最相关的上下文
    retrieved_docs = retrieve_document(query)
    context = " ".join(retrieved_docs)

    # 2. 构建符合中文 GPT-2 的 Prompt 格式
    prompt = f"背景知识：{context} 问题：{query} 回答："

    # 3. 将提示词编码为输入 Tensor
    inputs = tokenizer(prompt, return_tensors="pt")
    input_length = inputs.input_ids.shape[1]

    # 4. 使用模型生成响应
    outputs = model.generate(
        inputs.input_ids,
        attention_mask=inputs.attention_mask,
        max_new_tokens=100,  # 明确指定【新生成】的 token 数量，防止上下文被截断
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.9,
        repetition_penalty=1.2,  # 引入重复惩罚，防止死循环
        no_repeat_ngram_size=2,  # 避免连续重复短语
        pad_token_id=tokenizer.pad_token_id
    )

    # 5. 只解码模型新生成的内容（去除前面的 Prompt 部分）
    generated_tokens = outputs[0][input_length:]
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return response


# 测试查询
query_text = "什么是机器学习？"
response = generate_response(query_text)

print("查询问题:", query_text)
print("检索到的参考文档:", retrieve_document(query_text)[0])
print("生成的回答:\n", response)
