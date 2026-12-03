from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import threading
import time
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

# 设置运行设备与高精度同步计时
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"当前运行设备: {device}")


def sync_time():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


# ==============================================================================
# Step 1: 初始化中文数据集与开源模型
# ==============================================================================
data = [
    "Python编程是数据科学的基础。",
    "机器学习可以用于图像分类和自然语言处理。",
    "深度学习在计算机视觉中取得了巨大的进展。",
    "生成式AI用于自动生成文本和语言翻译。",
    "向量检索可以提高信息检索的准确性。",
]

model_embed = SentenceTransformer("BAAI/bge-small-zh-v1.5", device=device)
embeddings_matrix = model_embed.encode(
    data, normalize_embeddings=True
).astype("float32")

dimension = embeddings_matrix.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings_matrix)

gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
model_generate = AutoModelForCausalLM.from_pretrained(
    gen_model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model_generate.eval()


# ==============================================================================
# Step 2: 线程安全且带容量上限的 LRU 缓存管理
# ==============================================================================
class ThreadSafeLRUCache:

    def __init__(self, maxsize=256):
        self.maxsize = maxsize
        self._cache = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._cache:
                return None, False
            self._cache.move_to_end(key)
            return self._cache[key], True

    def put(self, key, value):
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key] = value
                return
            if len(self._cache) >= self.maxsize:
                self._cache.popitem(last=False)
            self._cache[key] = value


embed_cache = ThreadSafeLRUCache(maxsize=256)
generate_cache = ThreadSafeLRUCache(maxsize=256)
model_infer_lock = threading.Lock()


def get_cached_embedding(query):
    normalized_query = query.strip()
    cached_vec, hit = embed_cache.get(normalized_query)
    if hit:
        return cached_vec, True

    with model_infer_lock:
        # 双重检查，避免并发击穿重复计算
        cached_vec, hit = embed_cache.get(normalized_query)
        if hit:
            return cached_vec, True
        embedding = model_embed.encode(
            [normalized_query], normalize_embeddings=True
        ).astype("float32")
        if device == "cuda":
            torch.cuda.synchronize()
        embed_cache.put(normalized_query, embedding)
        return embedding, False


def get_cached_generation(
    prompt, max_new_tokens=80, temperature=0.7, top_p=0.85
):
    cache_key = (prompt, max_new_tokens, temperature, top_p)
    cached_text, hit = generate_cache.get(cache_key)
    if hit:
        return cached_text, True

    with model_infer_lock:
        cached_text, hit = generate_cache.get(cache_key)
        if hit:
            return cached_text, True

        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        input_len = inputs.input_ids.shape[1]

        with torch.no_grad():
            outputs = model_generate.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
            if device == "cuda":
                torch.cuda.synchronize()

        generated_text = tokenizer.decode(
            outputs[0][input_len:], skip_special_tokens=True
        ).strip()
        generate_cache.put(cache_key, generated_text)
        return generated_text, False


# ==============================================================================
# Step 3: 单条 RAG 处理函数
# ==============================================================================
def process_single_rag(query, top_k=2, max_new_tokens=80):
    t_start = sync_time()

    query_embedding, embed_hit = get_cached_embedding(query)

    k = min(top_k, len(data))
    _, indices = index.search(query_embedding, k)

    retrieved_texts = []
    for rank in range(k):
        idx = int(indices[0][rank])
        if idx != -1 and 0 <= idx < len(data):
            retrieved_texts.append(data[idx])

    context = "\n".join(retrieved_texts)
    prompt = f"请根据以下资料回答问题。\n\n资料：\n{context}\n\n问题：{query}\n\n回答："

    response, gen_hit = get_cached_generation(
        prompt, max_new_tokens=max_new_tokens
    )
    elapsed = sync_time() - t_start

    return {
        "response": response,
        "elapsed": elapsed,
        "embed_hit": embed_hit,
        "gen_hit": gen_hit,
    }


# ==============================================================================
# Step 4: 串行基线与线程池并发执行
# ==============================================================================
def run_queries_sequential(queries, top_k=2, max_new_tokens=80):
    t0 = sync_time()
    results = {q: process_single_rag(q, top_k, max_new_tokens) for q in queries}
    total_time = sync_time() - t0
    return results, total_time


def run_queries_parallel(queries, top_k=2, max_new_tokens=80, max_workers=3):
    t0 = sync_time()
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_query = {
            executor.submit(
                process_single_rag, q, top_k, max_new_tokens
            ): q
            for q in queries
        }
        for future in future_to_query:
            q = future_to_query[future]
            try:
                results[q] = future.result()
            except Exception as e:
                results[q] = {
                    "response": f"处理失败: {e}",
                    "elapsed": 0.0,
                    "embed_hit": False,
                    "gen_hit": False,
                }
    total_time = sync_time() - t0
    return results, total_time


# ==============================================================================
# Step 5: 测试与对比
# ==============================================================================
if __name__ == "__main__":
    query_text = "Python在数据科学中的作用是什么？"

    print("=== 1. 首次查询（缓存未命中） ===")
    r1 = process_single_rag(query_text)
    print(
        f"耗时: {r1['elapsed']:.4f}s | embed_hit={r1['embed_hit']} | gen_hit={r1['gen_hit']}"
    )
    print(f"回答: {r1['response']}")

    print("\n=== 2. 二次相同查询（缓存命中） ===")
    r2 = process_single_rag(query_text)
    print(
        f"耗时: {r2['elapsed']:.4f}s | embed_hit={r2['embed_hit']} | gen_hit={r2['gen_hit']}"
    )
    print(f"回答: {r2['response']}")

    test_queries = [
        "Python在数据科学中的作用是什么？",
        "机器学习可以用来做什么？",
        "生成式AI有哪些主要用途？",
    ]

    print("\n=== 3. 串行执行基线 ===")
    seq_res, seq_total = run_queries_sequential(test_queries)
    print(f"串行总耗时: {seq_total:.4f}s")

    print("\n=== 4. 线程池并发执行 ===")
    par_res, par_total = run_queries_parallel(test_queries, max_workers=3)
    speedup = (seq_total / par_total) if par_total > 1e-9 else 0.0
    print(f"并发总耗时: {par_total:.4f}s | 加速比: {speedup:.2f}x")

    for q, info in par_res.items():
        print(
            f"\n[问题]: {q}\n"
            f"[耗时]: {info['elapsed']:.4f}s | embed_hit={info['embed_hit']} | gen_hit={info['gen_hit']}\n"
            f"[回答]: {info['response']}"
        )
