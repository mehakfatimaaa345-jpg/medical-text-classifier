import re
import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ---------- Page setup ----------
st.set_page_config(page_title="Medical Text Classifier", page_icon="🩺", layout="centered")

# ---------- NLTK resources (downloaded once) ----------
@st.cache_resource
def load_nltk():
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)
    return set(stopwords.words("english")), WordNetLemmatizer()

stop_words, lemmatizer = load_nltk()

# ---------- Load model and vectorizer ----------
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_files()

# ---------- Same cleaning function as training ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words
             if w not in stop_words and len(w) > 2]
    return " ".join(words)

# ---------- User interface ----------
st.title("🩺 Medical Transcription Classifier")
st.write("Paste a medical transcription and the model will predict its "
         "medical specialty.")

with st.sidebar:
    st.header("About")
    st.write("**Model:** Logistic Regression")
    st.write("**Features:** TF-IDF (unigrams + bigrams)")
    st.write("**Dataset:** Medical Transcriptions (Kaggle)")
    st.write("**Classes:**")
    for c in model.classes_:
        st.write(f"- {c}")

user_text = st.text_area("Enter medical text here:", height=200,
                         placeholder="e.g. The patient underwent an echocardiogram showing left ventricular hypertrophy...")

if st.button("Predict", type="primary"):
    if len(user_text.split()) < 3:
        st.warning("Please enter a longer text (at least a few words).")
    else:
        cleaned = clean_text(user_text)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]
        probs = model.predict_proba(vector)[0]

        st.success(f"Predicted Specialty: **{prediction}**")
        st.metric("Confidence", f"{probs.max() * 100:.1f}%")

        prob_df = pd.DataFrame({
            "Specialty": model.classes_,
            "Probability (%)": (probs * 100).round(1)
        }).sort_values("Probability (%)", ascending=False)

        st.subheader("Probability scores")
        st.bar_chart(prob_df.set_index("Specialty"))
        st.dataframe(prob_df, hide_index=True, use_container_width=True)

st.caption("NLP Semester Project: Multiclass Text Classification")