"""
train_model.py
--------------
Step 5 of SentWell-Hinglish:
Trains a beginner-friendly Machine Learning classifier using:
- TF-IDF (TfidfVectorizer) to convert Hinglish text into numbers
- Logistic Regression (LogisticRegression) to predict one of the 8 core emotions

Saves the trained model (`emotion_model.pkl`) and vectorizer (`vectorizer.pkl`)
so the chatbot can load them offline without internet access.
"""

from pathlib import Path
import pickle
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "master_dataset.csv"
MODEL_PATH = BASE_DIR / "emotion_model.pkl"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl"

CORE_EMOTIONS = [
    "Happiness",
    "Sadness",
    "Anxiety",
    "Frustration",
    "Motivation",
    "Confusion",
    "Sarcasm",
    "Reassurance",
]


def preprocess_hinglish_text(text: str) -> str:
    """
    Basic text cleaning for Hinglish sentences:
    - Lowercase the text
    - Keep letters, numbers, and spaces (remove punctuation symbols)
    Note: We intentionally do NOT remove English stopwords, because Hinglish words
    like 'nahi', 'mat', 'hai', 'kya' carry important emotional meaning.
    """
    text = str(text).lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return " ".join(text.split())


def load_training_data() -> pd.DataFrame:
    """Load `master_dataset.csv`, keep core emotions, and remove duplicate texts."""
    df = pd.read_csv(DATASET_PATH, keep_default_na=False)

    # Keep only rows belonging to the 8 core emotions (excludes 4 'Neutral / Other' rows)
    df = df[df["Emotion"].isin(CORE_EMOTIONS)].copy()

    # Clean text and remove repeated phrases so the same text never appears
    # in both the training set and the test set (prevents data leakage).
    df["clean_text"] = df["Text"].apply(preprocess_hinglish_text)
    df = df[df["clean_text"] != ""].drop_duplicates(subset=["clean_text"], keep="first")
    return df.reset_index(drop=True)


def train_and_save_model() -> None:
    """Train TF-IDF + Logistic Regression, print honest metrics, and save .pkl files."""
    df = load_training_data()
    print(f"Usable unique Hinglish samples across 8 emotions: {len(df)}")
    print("\nClass counts used for training/testing:")
    print(df["Emotion"].value_counts())

    X = df["clean_text"]
    y = df["Emotion"]

    # 80% training, 20% testing with stratify=y so every emotion appears in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF converts words and 2-word Hinglish phrases (bigrams) into numeric weights
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=3000,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Logistic Regression with class_weight='balanced' handles uneven class sizes
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train_tfidf, y_train)

    # Evaluate honestly on the unseen 20% test split
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Test Accuracy (honest baseline): {accuracy:.2%}")
    print("\nClassification Report (Test Set):")
    print(classification_report(y_test, y_pred, zero_division=0))

    print(
        "Note on limitations: With ~220 unique Hinglish samples across 8 classes and "
        "natural annotator disagreement, modest accuracy is expected for a baseline model."
    )

    # Save vectorizer and model using pickle for offline chatbot predictions
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"\nSaved vectorizer to: {VECTORIZER_PATH}")
    print(f"Saved model to:      {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_model()
