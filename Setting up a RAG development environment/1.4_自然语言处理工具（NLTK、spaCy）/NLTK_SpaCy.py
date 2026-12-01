import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import spacy

# 下载必要的资源
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# 示例文本
text="RAG, or Retrieval-Augmented Generation,\
 is a powerful tool in AI research."

# 分词
tokens=word_tokenize(text)

# 去除停用词
filtered_tokens=[word for word in tokens\
 if word.lower() not in stopwords.words('english')]

# 词形还原
lemmatizer=WordNetLemmatizer()
lemmatized_tokens=[lemmatizer.lemmatize(token) for token in filtered_tokens]

print("原始文本:", text)
print("分词结果:", tokens)
print("去除停用词结果:", filtered_tokens)
print("词形还原结果:", lemmatized_tokens)

# 加载spaCy的预训练模型
nlp=spacy.load("en_core_web_sm")

# 示例文本
text="OpenAI developed the powerful language model GPT-4, which revolutionized AI research."

# 处理文本
doc=nlp(text)

# 提取并打印命名实体
entities=[(entity.text, entity.label_) for entity in doc.ents]
print("原始文本:", text)
print("命名实体识别结果:", entities)
