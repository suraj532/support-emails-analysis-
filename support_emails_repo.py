# Directory: support-emails-analysis/

# ============================
# File: README.md
# ============================
"""
# Support Emails Analysis

This project analyzes a dataset of customer support emails. It includes text preprocessing, exploratory data analysis (EDA), and a simple classification pipeline for categorizing support queries.

## Project Structure
```
support-emails-analysis/
│── data/
│   └── Sample_Support_Emails_Dataset.csv
│
│── notebooks/
│   └── analysis.ipynb     # Exploratory analysis and visualizations
│
│── src/
│   └── preprocess.py      # Functions for text cleaning & preprocessing
│   └── classify.py        # Simple ML pipeline for email classification
│   └── utils.py           # Helper functions
│
│── requirements.txt       # Dependencies
│── README.md              # Documentation
```

## Setup Instructions
1. Clone the repository:
   ```bash
   git clone <repo_url>
   cd support-emails-analysis
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the notebook for EDA:
   ```bash
   jupyter notebook notebooks/analysis.ipynb
   ```

4. Use the scripts in `src/` for preprocessing and classification.

## Features
- Data cleaning and preprocessing of email text
- Exploratory Data Analysis (EDA) with charts
- Simple classification model to categorize emails (Billing, Login, General, etc.)

"""

# ============================
# File: requirements.txt
# ============================
"""
pandas
numpy
scikit-learn
matplotlib
seaborn
nltk
jupyter
"""

# ============================
# File: src/preprocess.py
# ============================
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

def clean_text(text: str) -> str:
    """
    Lowercase, remove special characters, stopwords, and extra spaces.
    """
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

# ============================
# File: src/classify.py
# ============================
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from preprocess import clean_text

def train_classifier(csv_path: str):
    df = pd.read_csv(csv_path)

    # Simple heuristic labels (based on subject keywords)
    def label_issue(subject):
        s = subject.lower()
        if "billing" in s or "payment" in s:
            return "Billing"
        elif "login" in s or "access" in s or "password" in s:
            return "Login Issue"
        elif "account" in s or "verification" in s:
            return "Account"
        else:
            return "General"

    df['label'] = df['subject'].apply(label_issue)

    # Preprocess text (subject + body)
    df['text'] = (df['subject'] + " " + df['body']).apply(clean_text)

    X = df['text']
    y = df['label']

    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)

    model = MultinomialNB()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print(classification_report(y_test, preds))
    return model, vectorizer

# ============================
# File: src/utils.py
# ============================
import pandas as pd

def load_data(path: str):
    return pd.read_csv(path)

# ============================
# File: notebooks/analysis.ipynb
# ============================
"""
# Support Emails Analysis

This notebook performs exploratory data analysis (EDA) on the support emails dataset.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocess import clean_text

# Load dataset
df = pd.read_csv("../data/Sample_Support_Emails_Dataset.csv")

# Basic info
df.info()
df.head()

# Preprocess subjects for word frequency
df['clean_subject'] = df['subject'].apply(clean_text)

# Plot sender frequency
plt.figure(figsize=(8,5))
df['sender'].value_counts().plot(kind='bar')
plt.title("Most Frequent Senders")
plt.ylabel("Count")
plt.show()

# Plot busiest days
df['sent_date'] = pd.to_datetime(df['sent_date'])
df['date'] = df['sent_date'].dt.date
plt.figure(figsize=(8,5))
df['date'].value_counts().sort_index().plot(kind='line')
plt.title("Emails Over Time")
plt.ylabel("Count")
plt.show()
