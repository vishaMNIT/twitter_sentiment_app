import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import nltk

nltk.download('stopwords')

# Page config
st.set_page_config(
    page_title="Twitter Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

# Load model & vectorizer
model = pickle.load(open("trained_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

port_stem = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [port_stem.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# UI
st.title("Twitter Sentiment Analysis")
st.write("Analyze whether a tweet is **Positive** or **Negative**")

user_input = st.text_area("Enter a tweet:", height=150)

if st.button("Analyze Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter some text")
    else:
        processed = preprocess(user_input)
        vectorized = vectorizer.transform([processed])
        prediction = model.predict(vectorized)

        if prediction[0] == 1:
            st.success("Positive Tweet")
        else:
            st.error("Negative Tweet")
