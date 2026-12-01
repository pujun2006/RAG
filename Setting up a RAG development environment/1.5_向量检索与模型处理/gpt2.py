from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# 加载GPT-2模型和分词器
model_name="gpt2"
tokenizer=GPT2Tokenizer.from_pretrained(model_name)
model=GPT2LMHeadModel.from_pretrained(model_name)

# 示例文本
prompt="Artificial intelligence can help in"

# 对输入文本进行编码并生成输出
inputs=tokenizer(prompt, return_tensors="pt")
output_sequences=model.generate(
    input_ids=inputs["input_ids"],
    max_length=50,  # 生成文本的最大长度
    num_return_sequences=1,  # 返回序列数量
    no_repeat_ngram_size=2,  # 防止重复
    top_k=50,  # 控制随机采样的候选范围
    top_p=0.95,  # 控制候选分布的累积概率
    temperature=0.7,  # 控制生成的“创造性”
)

# 解码生成的文本
generated_text=tokenizer.decode(output_sequences[0],skip_special_tokens=True)
print("输入提示语:", prompt)
print("生成的文本:", generated_text)
