import streamlit as st
import os
import pickle
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = text.split()  # ✅ no nltk punkt needed

    y = []
    for i in text:
        if i.isalnum():
            y.append(i)

    y = [i for i in y if i not in stopwords.words('english')]
    y = [ps.stem(i) for i in y]

    return " ".join(y)

# ✅ absolute-path safe
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

tfidf = pickle.load(open(os.path.join(BASE_DIR, "vectorizer.pkl"), "rb"))
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))

st.title("Email / SMS Spam Classifier")

input_sms = st.text_area("Enter the message")

if st.button("Predict"):
    transformed_sms = transform_text(input_sms)
    vector_input = tfidf.transform([transformed_sms])
    result = model.predict(vector_input)[0]

    if result == 1:
        st.header("🚨 Spam")
    else:
        st.header("✅ Not Spam")
