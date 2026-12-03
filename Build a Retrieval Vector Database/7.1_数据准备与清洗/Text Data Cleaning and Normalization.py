import pandas as pd
import re
import string

# Step 1: 加载示例数据集
data = {
    "document_id": [1, 2, 3, 4, 5],
    "text": [
        "This is a test Document. It includes some \
typos and un@wanted symbols!!!",
        "Another example Text with redundant    \
 spaces  and capitalization issues.",
        "Duplicate entry entry. Duplicate entry entry.",
        "Some <html> tags need to be removed!</html>",
        "Text with numbers 1234 and special symbols #$%!"
    ]
}
df = pd.DataFrame(data)
print("原始数据：\n", df)


# Step 2: 去除冗余的空格和修正大小写
def clean_text(text):
    """
    清洗文本数据，去除冗余空格、修正大小写等
    """
    # 去除HTML标签
    text = re.sub(r'<.*?>', '', text)
    # 去除特殊字符
    text = re.sub(r'[^\w\s]', '', text)
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text)
    # 修正大小写
    return text.strip().lower()


# 应用清洗函数
df['cleaned_text'] = df['text'].apply(clean_text)
print("\n初步清洗后的数据：\n", df[['document_id', \
                           'cleaned_text']])

# Step 3: 去除重复项
df['cleaned_text'] = df['cleaned_text']. \
    apply(lambda x: ' '.join(dict.fromkeys(x.split())))
print("\n去除重复项后的数据：\n", df[['document_id', \
                            'cleaned_text']])

# Step 4: 删除常见无意义词
stopwords = set(["this", "is", "a", "and", "with", "some"])
df['final_text'] = df['cleaned_text'].apply(lambda x: \
                                                ' '.join([word for word in x.split() if word not in stopwords]))
print("\n去除停用词后的数据：\n", df[['document_id', 'final_text']])


# Step 5: 去除数字和标点符号
def remove_numbers_punctuation(text):
    """
    去除文本中的数字和标点符号
    """
    # 去除数字
    text = re.sub(r'\d+', '', text)
    # 去除标点符号
    return text.translate(str.maketrans('', '', string.punctuation))


df['final_text'] = df['final_text'].apply(remove_numbers_punctuation)
print("\n去除数字和标点符号后的数据：\n", df[['document_id', 'final_text']])

# Step 6: 拼写错误检测与纠正（使用假设性拼写修正库示例）
try:
    from spellchecker import SpellChecker

    spell = SpellChecker()


    def correct_spelling(text):
        """
        检查和修正拼写错误
        """
        corrected_text = " ".join([spell.correction(word) \
                                       if word in spell.unknown([word]) else word for word in text.split()])
        return corrected_text


    df['final_text'] = df['final_text'].apply(correct_spelling)
    print("\n拼写错误检测和修正后的数据：\n", df \
        [['document_id', 'final_text']])
except ImportError:
    print("\n注意：请安装 'pyspellchecker' 以启用拼写修正功能。")

# Step 7: 检查缺失值（示例数据无缺失值，此步骤以说明为主）
# 使用 `df.dropna()` 可删除包含缺失值的行，或使用`df.fillna("default")`填充缺失值

# 最终清理后的数据
print("\n最终清理后的数据：\n", df[['document_id', 'final_text']])
