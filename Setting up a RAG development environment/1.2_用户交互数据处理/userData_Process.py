import pandas as pd

# 模拟用户交互数据
data={
    "user_id": [101, 102, 103, 104, 101, 105],
    "question": [
        "What is AI?",
        "Explain deep learning.",
        "What is RAG?",
        None,
        "What is AI?",
        "Define machine learning."
    ],
    "response_time": [3.4, 2.2, 5.6, 3.1, 3.4, None] }

# 创建DataFrame
df=pd.DataFrame(data)
print(df)

# 数据预处理
# 1. 去重处理
df=df.drop_duplicates()
print(df)

# 2. 处理缺失值：填充缺失的问题和响应时间
df["question"].fillna("No question provided", inplace=True)
df["response_time"].fillna(df["response_time"].mean(), inplace=True)

# 3. 添加新特征列：问题长度
df["question_length"]=df["question"].apply(len)

print(df)

# 4. 统计每位用户的平均响应时间
user_avg_time=df.groupby("user_id")["response_time"].mean().reset_index()
user_avg_time.columns=["user_id", "avg_response_time"]

# 合并用户平均响应时间至原数据
df=pd.merge(df, user_avg_time, on="user_id", how="left")

# 打印处理后的数据
print("处理后的用户交互数据:")
print(df)

