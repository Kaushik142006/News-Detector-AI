import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from bs4 import BeautifulSoup

# Setup for NLTK (downloads only once)
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = stopwords.words("english")

# --- PAGE CONFIG ---
st.set_page_config(page_title="Fake News Classifier", page_icon="⚖️", layout="centered")

# --- STYLING (The "Good UI" Part) ---
st.markdown("""
    <style>
    .stTextArea textarea { font-size: 1.1rem !important; }
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 20px; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD ASSETS ---
@st.cache_resource
def load_files():
    with open("model_files/fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model_files/pipeline.pkl", "rb") as f:
        pipeline = pickle.load(f)
    return model, pipeline

# --- PREPROCESSING FUNCTION ---
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'(http|https|ftp|ssh)://\S+', '', text)
    text = BeautifulSoup(text, 'lxml').get_text()
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [ps.stem(word) for word in text if word not in stop_words]
    return ' '.join(text)

# --- APP LAYOUT ---
st.title("⚖️ News Verifier AI")
st.write("Paste the news content below to check if it's likely **Real** or **Fake**.")

# User Input Box
user_input = st.text_area("News Content", height=200, placeholder="Paste your article here...")

if st.button("Classify News"):
    if not user_input.strip():
        st.warning("⚠️ Please enter some text to classify.")
    else:
        try:
            # Load models
            model, pro = load_files()
            
            # Preprocess
            cleaned = preprocess_text(user_input)
            
            if cleaned.strip() == "":
                st.error("❌ The input provided is meaningless or too short.")
            else:
                # Transform & Predict
                user_t = pro.transform([cleaned])
                
                if user_t.sum() == 0:
                    st.info("🤷 The model does not recognize these words. Please try a different text.")
                else:
                    prediction = model.predict(user_t)
                    
                    # Modern Result Display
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