
import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="Amazon Sentiment Analysis",
    page_icon="📦",
    layout="wide"
)

# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #172554;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
    margin-bottom: 30px;
}

div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    height: 45px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

.result-card {
    padding: 25px;
    background-color: white;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    text-align: center;
}

.result-label {
    font-size: 16px;
    color: #64748b;
}

.result-value {
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.footer {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------
# NLTK SETUP
# -----------------------------------

@st.cache_resource
def load_nltk_resources():

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

    stop_words = set(stopwords.words("english"))
    stop_words = stop_words - {"no", "nor", "not"}

    lemmatizer = WordNetLemmatizer()

    return stop_words, lemmatizer


stop_words, lemmatizer = load_nltk_resources()

# -----------------------------------
# LOAD MODEL AND VECTORIZER
# -----------------------------------

@st.cache_resource
def load_model():

    with open("sentiment_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("sentiment_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


model, vectorizer = load_model()

# -----------------------------------
# TEXT PREPROCESSING
# -----------------------------------

def clean_text(doc):

    doc = str(doc)

    doc = re.sub(r'<.*?>', ' ', doc)

    doc = doc.lower()

    doc = re.sub(r'[^a-zA-Z\s]', ' ', doc)

    words = word_tokenize(doc)

    words = [
        word for word in words
        if word not in stop_words
    ]

    lemmatized_tokens = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(lemmatized_tokens)


# -----------------------------------
# APPLICATION HEADER
# -----------------------------------

st.markdown(
    '<div class="main-title">📦 Amazon Product Review Analyzer</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered sentiment analysis of customer product reviews'
    '</div>',
    unsafe_allow_html=True
)

# -----------------------------------
# INTRODUCTION
# -----------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.info("📊 **3 Sentiment Classes**")

with col2:
    st.info("🤖 **Multinomial Naive Bayes**")

with col3:
    st.info("📝 **Real-time Prediction**")

st.divider()

# -----------------------------------
# REVIEW INPUT
# -----------------------------------

st.subheader("📝 Enter Your Product Review")

st.write(
    "Type or paste an Amazon product review below "
    "to analyze its sentiment."
)

review = st.text_area(
    "Customer Review",
    placeholder="Example: The product quality is excellent. "
                "I really love it and would recommend it!",
    height=160
)

# -----------------------------------
# PREDICTION
# -----------------------------------

if st.button("🔍 Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a product review first.")

    else:

        cleaned_review = clean_text(review)

        if not cleaned_review.strip():
            st.warning("Please enter a review containing meaningful text.")

        else:

            review_vector = vectorizer.transform([cleaned_review])

            prediction = model.predict(review_vector)[0]

            probabilities = model.predict_proba(review_vector)[0]

            confidence = max(probabilities) * 100

            st.divider()

            st.subheader("📊 Sentiment Analysis Result")

            # Sentiment colors
            if prediction == "Positive":
                result_color = "#16a34a"
                emoji = "😊"

            elif prediction == "Negative":
                result_color = "#dc2626"
                emoji = "😞"

            else:
                result_color = "#d97706"
                emoji = "😐"

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-label">Predicted Sentiment</div>
                    <div class="result-value" style="color:{result_color}">
                        {emoji} {prediction}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            # Confidence
            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

            st.progress(float(confidence / 100))

            # Probability chart
            st.subheader("Sentiment Probability")

            probability_data = {
                "Sentiment": model.classes_,
                "Probability (%)": probabilities * 100
            }

            st.bar_chart(
                probability_data,
                x="Sentiment",
                y="Probability (%)"
            )

            st.caption(
                "Confidence represents the model's predicted class probability, "
                "not a guarantee that the prediction is correct."
            )

# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("""
<div class="footer">
    Amazon Product Review Sentiment Analysis |
    Built using Python, NLTK, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)
