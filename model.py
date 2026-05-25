import pandas as pd
import re
import pickle
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('stopwords')

df = pd.read_csv("data/fake_news_dataset.csv")

df.fillna('', inplace=True)

df['combined_text'] = df['source'].astype(str) + " " + df['author'].astype(str) + " " + df['category'].astype(str) + " " + df['text'].astype(str)

df['label'] = df['label'].apply(lambda x: 1 if str(x).strip().lower() == "real" else 0)

stop_words = set(stopwords.words("english"))
ps = PorterStemmer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'(http|https|ftp|ssh)://\S+', '', text)
    text = BeautifulSoup(text, 'lxml').get_text()
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [ps.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

df['cleaned_text'] = df['combined_text'].apply(preprocess_text)

y = df['label']
pro = CountVectorizer(max_features=10000, lowercase=True, ngram_range=(1,2))
x = pro.fit_transform(df['cleaned_text'])

model = MultinomialNB()
model.fit(x, y)

metadata = {
    'sources': sorted([str(s) for s in df['source'].unique() if s != '']),
    'authors': sorted([str(a) for a in df['author'].unique() if a != '']),
    'categories': sorted([str(c) for c in df['category'].unique() if c != ''])
}

with open("model_files/fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model_files/pipeline.pkl", "wb") as f:
    pickle.dump(pro, f)

with open("model_files/metadata.pkl", "wb") as f:
    pickle.dump(metadata, f)

print("Model, vectorizer, and metadata saved successfully")