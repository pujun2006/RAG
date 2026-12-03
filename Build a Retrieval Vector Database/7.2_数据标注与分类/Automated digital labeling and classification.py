import pandas as pd
import re

# Step 1: 加载示例数据
data={
    "document_id": [1, 2, 3, 4, 5],
    "text": [
        "Python教程：如何安装和使用Python环境",
        "深度学习介绍：使用TensorFlow进行图像分类",
        "数据分析入门：用Pandas和NumPy进行数据清理",
        "自然语言处理技术：介绍NLTK和spaCy的用法",
        "机器学习概述：分类与回归的应用"
    ]
}
df=pd.DataFrame(data)
print("原始数据：\n", df)

# Step 2: 定义标注与分类规则
def categorize_text(text):
    """
    根据关键词对文本进行分类
    """
    if re.search(r'Python|Pandas|NumPy', text, re.IGNORECASE):
        return '数据分析与编程'
    elif re.search(r'深度学习|TensorFlow|Keras', text, re.IGNORECASE):
        return '深度学习'
    elif re.search(r'自然语言处理|NLP|spaCy|NLTK', text, re.IGNORECASE):
        return '自然语言处理'
    elif re.search(r'机器学习|分类|回归', text, re.IGNORECASE):
        return '机器学习'
    else:
        return '其他'

def label_text(text):
    """
    根据特定模式对文本进行标注
    """
    labels=[]
    if re.search(r'Python|Pandas|NumPy', text, re.IGNORECASE):
        labels.append('数据分析')
    if re.search(r'TensorFlow|Keras|深度学习', text, re.IGNORECASE):
        labels.append('深度学习')
    if re.search(r'spaCy|NLTK|NLP|自然语言处理', text, re.IGNORECASE):
        labels.append('自然语言处理')
    if re.search(r'机器学习|分类|回归', text, re.IGNORECASE):
        labels.append('机器学习')
    return ', '.join(labels)

# Step 3: 应用标注和分类
df['category']=df['text'].apply(categorize_text)
df['labels']=df['text'].apply(label_text)

# 打印标注和分类后的数据
print("\n标注和分类后的数据：\n", df[['document_id',\
 'text', 'category', 'labels']])

# Step 4: 进一步的结构化操作
def generate_metadata(text):
    """
    基于文本内容生成元数据
    """
    word_count=len(text.split())
    contains_code='代码' in text
    return {'word_count': word_count, 'contains_code':\
 contains_code}

# 应用元数据生成
df['metadata']=df['text'].apply(generate_metadata)

# 打印添加了元数据的信息
print("\n添加元数据后的数据：\n", df[['document_id', \
'text', 'category', 'labels', 'metadata']])
