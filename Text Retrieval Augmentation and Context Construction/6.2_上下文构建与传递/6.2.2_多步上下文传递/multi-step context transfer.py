import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModel, AutoTokenizer, pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"

embed_model_name = "bert-base-chinese"
embed_tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
embed_model = AutoModel.from_pretrained(embed_model_name).to(device)
embed_model.eval()


def generate_embeddings(texts):
    inputs = embed_tokenizer(
        texts, return_tensors="pt", truncation=True, padding=True
    ).to(device)
    with torch.no_grad():
        outputs = embed_model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)
        sum_embeddings = torch.sum(outputs.last_hidden_state * mask, dim=1)
        sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
        embeddings = sum_embeddings / sum_mask
    return embeddings.cpu().numpy()


def retrieve_top_k(query_text, doc_texts, doc_embeddings, seen_indices, top_k=2):
    q_emb = generate_embeddings([query_text])[0]
    scores = cosine_similarity([q_emb], doc_embeddings)[0]
    ranked_indices = np.argsort(scores)[::-1]

    selected = []
    for idx in ranked_indices:
        if int(idx) not in seen_indices:
            selected.append(int(idx))
            seen_indices.add(int(idx))
        if len(selected) >= top_k:
            break
    return [doc_texts[i] for i in selected]


retrieved_texts = [
    "生成模型的上下文管理在对话系统中极其重要。",
    "在多轮对话中需要连续传递先前生成的内容以确保一致性。",
    "通过语义相似度计算，可以选择最相关的上下文内容。",
    "模型在每一步生成时依赖之前的上下文信息来生成连贯的回答。",
]
retrieved_embeddings = generate_embeddings(retrieved_texts)

gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
generator = pipeline(
    "text-generation",
    model=gen_model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

seen_doc_indices = set()
collected_evidences = []
qa_history = []

queries = [
    "在对话系统中如何确保生成内容的连贯性？",
    "在多轮对话中，上下文如何实现逐步传递？",
    "总结一下如何在对话系统中保持上下文的一致性。",
]

for step, q in enumerate(queries, start=1):
    # 根据当前问题与上一轮回答（若有）改写检索查询，实现步间再检索
    search_query = f"{q} {qa_history[-1]['ans']}" if qa_history else q
    new_docs = retrieve_top_k(
        search_query, retrieved_texts, retrieved_embeddings, seen_doc_indices, top_k=2
    )
    collected_evidences.extend(new_docs)

    evidence_block = "\n".join(f"- {doc}" for doc in collected_evidences)
    history_block = (
        "\n".join(f"问：{item['q']}\n答：{item['ans']}" for item in qa_history)
        if qa_history
        else "无"
    )

    prompt = (
        "请结合累计参考证据与历史问答回答当前问题，保持逻辑一致。\n\n"
        f"累计参考证据：\n{evidence_block}\n\n"
        f"历史问答：\n{history_block}\n\n"
        f"当前问题：{q}\n\n回答：\n"
    )

    output = generator(prompt, max_new_tokens=120, do_sample=False)
    ans = output[0]["generated_text"][len(prompt) :].strip()

    qa_history.append({"q": q, "ans": ans})
    print(f"\n--- 第 {step} 步回答 ---")
    print(ans)
