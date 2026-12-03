import threading
import time
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"当前运行设备: {device}")


def sync_time():
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


# ==============================================================================
# Step 1: 准备数据和中文嵌入模型
# ==============================================================================
data = [
    "Python编程是数据科学的基础。",
    "机器学习可以用于图像分类和自然语言处理。",
    "深度学习在计算机视觉中取得了巨大的进展。",
    "生成式AI用于自动生成文本和语言翻译。",
    "向量检索可以提高信息检索的准确性。",
]

model_embed = SentenceTransformer("BAAI/bge-small-zh-v1.5", device=device)

t0 = sync_time()
embeddings_matrix = model_embed.encode(
    data, normalize_embeddings=True
).astype("float32")
embedding_time = sync_time() - t0

t0 = sync_time()
dimension = embeddings_matrix.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings_matrix)
faiss_index_time = sync_time() - t0

# ==============================================================================
# Step 2: 初始化支持中文的生成模型
# ==============================================================================
gen_model_name = "Qwen/Qwen2.5-0.5B-Instruct"

t0 = sync_time()
tokenizer = AutoTokenizer.from_pretrained(gen_model_name)
model_generate = AutoModelForCausalLM.from_pretrained(
    gen_model_name,
    dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
).to(device)
model_generate.eval()
model_load_time = sync_time() - t0


# ==============================================================================
# Step 3: 带 TTFT 拆解与瓶颈归因的 RAG 函数
# ==============================================================================
def run_rag_once(query, top_k=3, max_new_tokens=80, temperature=0.7):
    times = {}
    metrics = {}

    # 1. 查询向量生成
    t0 = sync_time()
    query_embedding = model_embed.encode(
        [query], normalize_embeddings=True
    ).astype("float32")
    times["1_query_embedding"] = sync_time() - t0

    # 2. 向量检索与上下文拼接
    t0 = sync_time()
    k = min(top_k, len(data))
    scores, indices = index.search(query_embedding, k)

    retrieved_texts = []
    for rank in range(k):
        idx = indices[0][rank]
        if idx != -1 and 0 <= idx < len(data):
            retrieved_texts.append(data[idx])

    context = "\n".join(retrieved_texts)
    times["2_vector_search"] = sync_time() - t0

    metrics["context_chars"] = len(context)
    metrics["retrieved_chunks"] = len(retrieved_texts)

    # 3. 大模型生成（拆解 TTFT 与后续 Decode）
    prompt = f"请严格基于以下参考内容回答问题。\n\n参考内容：\n{context}\n\n问题：{query}\n\n回答："
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs.input_ids.shape[1]
    metrics["prompt_tokens"] = input_len

    streamer = TextIteratorStreamer(
        tokenizer, skip_prompt=True, skip_special_tokens=True
    )
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        top_p=0.85,
        pad_token_id=tokenizer.eos_token_id,
    )

    t_gen_start = sync_time()
    first_token_time = None
    chunks = []

    thread = threading.Thread(target=model_generate.generate, kwargs=gen_kwargs)
    thread.start()

    for new_text in streamer:
        if new_text and first_token_time is None:
            first_token_time = sync_time() - t_gen_start
        chunks.append(new_text)

    thread.join()
    t_gen_end = sync_time()
    total_gen_time = t_gen_end - t_gen_start

    if first_token_time is None:
        first_token_time = total_gen_time

    decode_time = max(0.0, total_gen_time - first_token_time)
    generated_text = "".join(chunks).strip()
    output_tokens = len(
        tokenizer.encode(generated_text, add_special_tokens=False)
    )

    times["3a_llm_ttft"] = first_token_time
    times["3b_llm_decode"] = decode_time
    metrics["output_tokens"] = output_tokens
    metrics["tokens_per_sec"] = (
        (output_tokens / decode_time) if decode_time > 1e-6 else 0.0
    )

    return generated_text, times, metrics, context


def diagnose_bottleneck(avg_times, avg_metrics):
    """基于阶段占比与规模指标给出初步瓶颈归因"""
    total = sum(avg_times.values())
    if total <= 0:
        return "总耗时过短，无法判定瓶颈。"

    ratios = {k: v / total for k, v in avg_times.items()}
    top_stage, top_ratio = max(ratios.items(), key=lambda x: x[1])

    hints = []
    if top_stage == "1_query_embedding":
        hints.append(
            "Query Embedding 占比最高：检查 Embedding 模型是否运行在 CPU、是否未做批处理或存在外部调用开销。"
        )
    elif top_stage == "2_vector_search":
        hints.append(
            "向量检索占比最高：数据量增大或索引参数过严时，需关注索引检索（HNSW/IVF）与文本组装开销。"
        )
    elif top_stage == "3a_llm_ttft":
        hints.append(
            f"首字延迟（TTFT）占比最高（当前 prompt_tokens={avg_metrics['prompt_tokens']:.0f}）：重点排查输入上下文是否过长、Prefill 计算或前缀缓存复用。"
        )
    elif top_stage == "3b_llm_decode":
        hints.append(
            f"解码生成（Decode）占比最高（当前 output_tokens={avg_metrics['output_tokens']:.0f}，生成速率={avg_metrics['tokens_per_sec']:.1f} tok/s）：重点排查输出长度、max_new_tokens 设置及设备推理吞吐。"
        )

    return f"主瓶颈阶段：{top_stage}（占总耗时 {top_ratio * 100:.1f}%）—— " + (
        hints[0] if hints else ""
    )


# ==============================================================================
# Step 4: 预热 + 多轮采样 + 延迟分析报告
# ==============================================================================
query_text = "Python在数据科学中的作用是什么？"
num_warmup = 1
num_runs = 5

for _ in range(num_warmup):
    run_rag_once(query_text, top_k=3, max_new_tokens=100, temperature=0.6)

all_times = []
all_metrics = []
last_response, last_context = "", ""

for _ in range(num_runs):
    resp, st, mt, ctx = run_rag_once(
        query_text, top_k=3, max_new_tokens=100, temperature=0.6
    )
    all_times.append(st)
    all_metrics.append(mt)
    last_response, last_context = resp, ctx

stage_keys = list(all_times[0].keys())
avg_times = {k: float(np.mean([r[k] for r in all_times])) for k in stage_keys}
max_times = {k: float(np.max([r[k] for r in all_times])) for k in stage_keys}
total_avg = sum(avg_times.values())

metric_keys = list(all_metrics[0].keys())
avg_metrics = {
    k: float(np.mean([m[k] for m in all_metrics])) for k in metric_keys
}

print("\n" + "=" * 55)
print("【检索获得的上下文】:\n", last_context)
print("\n【大模型生成的完整响应】:\n", last_response)
print("=" * 55)

print("\n【系统初始化耗时统计】:")
print(f"  ├─ 知识库 Embedding 提取耗时: {embedding_time:.4f} 秒")
print(f"  ├─ FAISS 向量数据库索引构建: {faiss_index_time:.4f} 秒")
print(f"  └─ 大语言模型加载耗时:       {model_load_time:.4f} 秒")

print(f"\n【多轮查询延迟拆解（预热 {num_warmup} 次，统计 {num_runs} 次均值）】:")
for k in stage_keys:
    pct = (avg_times[k] / total_avg * 100) if total_avg > 0 else 0.0
    print(
        f"  ├─ {k:<20} 均值: {avg_times[k]:.4f}s | 最大: {max_times[k]:.4f}s | 占比: {pct:5.1f}%"
    )
print(f"  └─ {'total_end_to_end':<20} 均值: {total_avg:.4f}s")

print("\n【关联规模与吞吐指标】:")
print(
    f"  ├─ 召回片段数: {avg_metrics['retrieved_chunks']:.1f} | 上下文字符数: {avg_metrics['context_chars']:.0f}"
)
print(
    f"  ├─ Prompt Tokens: {avg_metrics['prompt_tokens']:.0f} | 输出 Tokens: {avg_metrics['output_tokens']:.0f}"
)
print(f"  └─ Decode 生成速率: {avg_metrics['tokens_per_sec']:.2f} tokens/s")

print("\n【瓶颈定位结论】:")
print("  " + diagnose_bottleneck(avg_times, avg_metrics))
