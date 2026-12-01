import numpy as np

# 模拟用户问题向量和数据库回答向量
user_questions=np.array([
    [0.1, 0.8, 0.5],
    [0.7, 0.3, 0.6],
    [0.4, 0.4, 0.7] ])


db_answers=np.array([
    [0.2, 0.9, 0.4],
    [0.8, 0.1, 0.5],
    [0.5, 0.5, 0.5] ])

# 计算余弦相似度函数
def cosine_similarity(v1, v2):
    dot_product=np.dot(v1, v2)
    norm_v1=np.linalg.norm(v1)
    norm_v2=np.linalg.norm(v2)
    return dot_product / (norm_v1 * norm_v2)

# 计算每个问题和每个回答的相似度
similarity_matrix =np.zeros((user_questions.shape[0], db_answers.shape[0]))

for i in range(user_questions.shape[0]):
    for j in range(db_answers.shape[0]):
        similarity_matrix[i,j]=cosine_similarity(user_questions[i],
                            db_answers[j])
# 打印相似度矩阵
print("用户问题和数据库回答的相似度矩阵:")
print(similarity_matrix)
# 找出最相似回答的索引
most_similar_answers=np.argmax(similarity_matrix, axis=1)
# 打印每个问题的最佳回答索引
for idx, answer_idx in enumerate(most_similar_answers):
    print(f"用户问题 {idx+1} 最相似的回答索引为: {answer_idx}")
