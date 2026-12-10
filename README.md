# 📦 Amazon Product Review Sentiment Analysis

## 📌 Project Overview

Amazon Product Review Sentiment Analysis is a Machine Learning and Natural Language Processing (NLP) project that analyzes customer reviews and classifies them into three sentiment categories:

- 😊 Positive
- 😞 Negative
- 😐 Neutral

The project uses **Multinomial Naive Bayes** to predict the sentiment of customer reviews. A Streamlit web application allows users to enter a review and receive an instant prediction.

## 🎯 Objectives

- Analyze customer opinions from Amazon product reviews.
- Perform text preprocessing and cleaning.
- Convert textual data into numerical features.
- Train a Multinomial Naive Bayes classification model.
- Evaluate model performance.
- Build an interactive web application for real-time sentiment prediction.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- NLTK
- Scikit-learn
- Streamlit
- Natural Language Processing (NLP)
- Matplotlib and Seaborn

## 📂 Project Structure

```text
Amazon-Sentiment-Analysis/
│
├── app.py
├── requirements.txt
├── sentiment_model.pkl
├── sentiment_vectorizer.pkl
├── README.md
└── .gitignore
```

## ⚙️ Project Workflow

1. Dataset Collection
2. Data Understanding and Exploratory Data Analysis
3. Missing Value and Duplicate Handling
4. Sentiment Label Creation
5. Text Preprocessing
6. Train-Test Split
7. Text Vectorization
8. Model Training using Multinomial Naive Bayes
9. Model Evaluation
10. Model Saving
11. Streamlit Application Development

## 🧹 Text Preprocessing

The following preprocessing techniques are used:

- Lowercase conversion
- HTML tag removal
- Special character removal
- Tokenization
- Stopword removal
- Lemmatization

## 🤖 Machine Learning Algorithm

**Multinomial Naive Bayes**

Multinomial Naive Bayes is used for classifying text data into Positive, Negative, and Neutral categories.

The trained model and vectorizer are saved using Pickle for reuse in the Streamlit application.

## 📊 Application Features

- User-friendly interface
- Customer review text input
- Real-time sentiment prediction
- Prediction confidence display
- Sentiment probability visualization
- Three-class sentiment classification

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Amazon-Sentiment-Analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

```bash
streamlit run app.py
```

## 📈 Prediction Output

The application predicts one of the following:

| Sentiment | Description |
|---|---|
| Positive | Customer expresses satisfaction |
| Negative | Customer expresses dissatisfaction |
| Neutral | Customer expresses a mixed or moderate opinion |

## 🌐 Deployment

The application is intended to be deployed using **Streamlit Community Cloud**.


---

⭐ If you find this project useful, consider giving the repository a star!
