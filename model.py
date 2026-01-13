from nltk.stem import PorterStemmer
import pandas as pd
from nltk.corpus import stopwords
import re
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

df=pd.read_csv("data/fake_and_real_news.csv")
corpus=[]
stop_words=set(stopwords.words("english"))
ps=PorterStemmer()

for i in range(len(df)):
    review = df['Text'][i]
    review = review.lower()

    # remove urls
    review = re.sub(r'(http|https|ftp|ssh)://\S+', '', review)

    # remove html tags
    review = BeautifulSoup(review, 'lxml').get_text()

    # remove special characters
    review = re.sub('[^a-zA-Z]', ' ', review)

    # split
    review = review.split()

    # remove stopwords + lemmatize
    review = [ps.stem(word) for word in review if word not in stop_words]

    # join back
    review = ' '.join(review)

    corpus.append(review)

df['label']=df['label'].apply(lambda x: 1 if x=="Real" else 0)

y=df['label']

pro=CountVectorizer(max_features=10000,lowercase=True,ngram_range=(1,2))
x=pro.fit_transform(corpus)

model=MultinomialNB()
model=model.fit(x,y)

with open("model_files/fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model_files/pipeline.pkl", "wb") as f:
    pickle.dump(pro, f)

print("Model and vectorizer saved successfully")