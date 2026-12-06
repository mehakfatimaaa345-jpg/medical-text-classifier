# Medical Transcription Classifier

Multiclass NLP text classification project with a Streamlit web app.

**Student:** Mehak Fatima
**Live App:** https://medical-text-classifier-eie99xgknlxmiofp54vdmy.streamlit.app
**Dataset:** https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions

## Problem
Classify medical transcriptions into their medical specialty.

- **Input column:** transcription
- **Target column:** medical_specialty
- **Dataset size:** 4999 rows, 40 classes, reduced to 1473 rows and 7 classes after cleaning
- **Classes:** Cardiovascular / Pulmonary, Gastroenterology, Neurology, Obstetrics / Gynecology, Orthopedic, Radiology, Urology

## Method
- **Preprocessing:** lowercasing, removing numbers and punctuation, stopword removal, lemmatization
- **Representation:** TF-IDF (unigrams and bigrams, 5000 features)
- **Models:** Logistic Regression (89.2%), Multinomial Naive Bayes (80.0%), Linear SVM (90.2%)
- **Final model:** Logistic Regression, because it provides probability scores for the app

## Files
- `app.py`: Streamlit web app
- `model.pkl`, `vectorizer.pkl`: saved model and TF-IDF vectorizer
- `requirements.txt`: libraries
- `FA24-BBD-049_NLP_Project.ipynb`: full notebook

## Run locally
pip install -r requirements.txt
streamlit run app.py
