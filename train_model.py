"""
SMS Spam Detection — Model Training Script
==========================================
Run this script ONCE to train the Naïve Bayes model on the
UCI SMS Spam Collection dataset and save the artefacts.

Usage:
    python train_model.py

Output:
    model/spam_model.pkl    — trained MultinomialNB classifier
    model/vectorizer.pkl    — fitted TF-IDF vectorizer

Dataset:
    Place 'SMSSpamCollection' (tab-separated, no header) inside a
    'data/' folder, OR let this script auto-download it from the web.
"""

import os
import pickle
import urllib.request
import zipfile
import re
import string

import nltk
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix, classification_report
)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ── NLTK setup ────────────────────────────────────────────────────────────────
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
except Exception as e:
    print(f"NLTK download failed: {e}")
    print("Please ensure internet connection and try again.")
    raise SystemExit(1)

stemmer    = PorterStemmer()
stop_words = set(stopwords.words('english'))

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR        = 'data'
RAW_FILE        = os.path.join(DATA_DIR, 'SMSSpamCollection')
MODEL_DIR       = 'model'
MODEL_PATH      = os.path.join(MODEL_DIR, 'spam_model.pkl')
VECTORIZER_PATH = os.path.join(MODEL_DIR, 'vectorizer.pkl')

os.makedirs(DATA_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load / Download Dataset
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset() -> pd.DataFrame:
    """
    Load the SMS Spam Collection dataset.

    Tries local file first; if missing, downloads from UCI ML Repository.
    Returns a DataFrame with columns ['label', 'message'].
    """
    if not os.path.exists(RAW_FILE):
        print("Dataset not found locally. Downloading from UCI ML Repository ...")
        url     = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip'
        zip_path = os.path.join(DATA_DIR, 'smsspamcollection.zip')
        try:
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(DATA_DIR)
            os.remove(zip_path)
            print("Download complete.")
        except Exception as e:
            print(f"Download failed: {e}")
            print("   Please manually download the dataset from:")
            print("   https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
            print(f"   and place 'SMSSpamCollection' in the '{DATA_DIR}/' folder.")
            raise SystemExit(1)

    df = pd.read_csv(
        RAW_FILE,
        sep='\t',
        header=None,
        names=['label', 'message'],
        encoding='latin-1'
    )
    print(f"Dataset loaded: {len(df)} messages  "
          f"(spam={df['label'].value_counts()['spam']}, "
          f"ham={df['label'].value_counts()['ham']})")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Text Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline for a single SMS message:
      1. Lowercase
      2. Remove punctuation / numbers / special chars
      3. Tokenize
      4. Remove stopwords
      5. Porter stemming
    """
    text   = text.lower()
    text   = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [
        stemmer.stem(w)
        for w in tokens
        if w not in stop_words and len(w) > 1
    ]
    return ' '.join(tokens)


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply preprocessing to every message in the dataset."""
    print("Preprocessing messages …")
    df = df.copy()
    df['processed'] = df['message'].apply(preprocess_text)
    # Remove rows where preprocessing yields an empty string
    df = df[df['processed'].str.strip() != '']
    print(f"Preprocessing complete. {len(df)} messages remaining.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Feature Extraction (TF-IDF)
# ─────────────────────────────────────────────────────────────────────────────
def extract_features(df: pd.DataFrame):
    """
    Convert processed text to TF-IDF feature matrix.

    Returns:
        X     — TF-IDF feature matrix (sparse)
        y     — label Series ('spam' / 'ham')
        vectorizer — fitted TfidfVectorizer
    """
    print("Extracting TF-IDF features …")
    vectorizer = TfidfVectorizer(
        max_features=5000,   # keep top 5 000 terms
        ngram_range=(1, 2),  # unigrams + bigrams
        sublinear_tf=True    # apply log(1+tf) scaling
    )
    X = vectorizer.fit_transform(df['processed'])
    y = df['label']
    print(f"Feature matrix shape: {X.shape}")
    return X, y, vectorizer


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Train Naïve Bayes Classifier
# ─────────────────────────────────────────────────────────────────────────────
def train_model(X, y):
    """
    Split data, train MultinomialNB, and print evaluation metrics.

    Returns:
        model  — trained MultinomialNB instance
        X_test, y_test — held-out test set (for metric printing)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nTraining on {X_train.shape[0]} samples …")

    model = MultinomialNB(alpha=0.1)   # Laplace smoothing (alpha=0.1)
    model.fit(X_train, y_train)
    print("Model trained.")

    # ── Evaluation ────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)

    print("\n" + "─" * 50)
    print("  MODEL EVALUATION  (test set)")
    print("─" * 50)
    print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision : {precision_score(y_test, y_pred, pos_label='spam'):.4f}")
    print(f"  Recall    : {recall_score(y_test, y_pred, pos_label='spam'):.4f}")
    print(f"  F1-Score  : {f1_score(y_test, y_pred, pos_label='spam'):.4f}")
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
    print(f"         Ham   Spam")
    print(f"  Ham  [ {cm[0,0]:4d}  {cm[0,1]:4d} ]")
    print(f"  Spam [ {cm[1,0]:4d}  {cm[1,1]:4d} ]")
    print("\nFull Classification Report:")
    print(classification_report(y_test, y_pred))
    print("─" * 50)

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Save Model & Vectorizer
# ─────────────────────────────────────────────────────────────────────────────
def save_artefacts(model, vectorizer):
    """Pickle and persist the trained model and fitted vectorizer."""
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"\nModel saved     -> {MODEL_PATH}")
    print(f"Vectorizer saved -> {VECTORIZER_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("  SMS Spam Detector — Model Training")
    print("=" * 50)

    df         = load_dataset()
    df         = preprocess_dataset(df)
    X, y, vec  = extract_features(df)
    model      = train_model(X, y)
    save_artefacts(model, vec)

    print("\nDone! You can now start the web app with:  python app.py")
