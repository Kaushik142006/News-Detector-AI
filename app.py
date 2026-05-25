import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from bs4 import BeautifulSoup

nltk.download('stopwords', quiet=True)
ps = PorterStemmer()
stop_words = set(stopwords.words("english"))

st.set_page_config(page_title="Context-Aware Misinformation Identification", page_icon="⚖️", layout="centered")

st.markdown("""
    <style>
    .stTextArea textarea { font-size: 1.1rem !important; }
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 20px; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_files():
    with open("model_files/fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_files/pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
    with open("model_files/metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    return model, pipeline, metadata

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'(http|https|ftp|ssh)://\S+', '', text)
    text = BeautifulSoup(text, 'lxml').get_text()
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [ps.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

try:
    model, pro, metadata = load_files()
except FileNotFoundError:
    st.error("Model files not found. Please run model.py first.")
    st.stop()

st.title("Context-Aware Misinformation Identification Using NLP and Machine Learning")
st.write("Provide the news details below to verify its authenticity.")

news_source = st.selectbox("Select News Source", [""] + metadata.get('sources', []))
author_name = st.selectbox("Select Author Name", [""] + metadata.get('authors', []))
news_category = st.selectbox("Select Category", [""] + metadata.get('categories', []))
news_content = st.text_area("News Content", height=200, placeholder="Paste the main article text here...")

if st.button("Classify News"):
    if not news_content.strip():
        st.warning("⚠️ Please enter the news content to classify.")
    else:
        try:
            combined_input = f"{news_source} {author_name} {news_category} {news_content}"
            cleaned = preprocess_text(combined_input)
            
            if cleaned.strip() == "":
                st.error("❌ The input provided is meaningless or too short.")
            else:
                user_t = pro.transform([cleaned])
                
                if user_t.sum() == 0:
                    st.info("🤷 The model does not recognize these words. Please try a different text.")
                else:
                    prediction = model.predict(user_t)
                    
                    st.subheader("Analysis Result:")
                    if prediction[0] == 0:
                        st.error("🚨 FAKE NEWS DETECTED")
                        st.markdown("Be cautious! This content matches patterns often found in misinformation.")
                    else:
                        st.success("✅ REAL NEWS DETECTED")
                        st.markdown("This content appears consistent with factual news reporting.")
                        
        except Exception as e:
            st.error(f"An error occurred: {e}")

st.markdown("---")
st.caption("Machine Learning Project | Designed for Accuracy")