"""
SMS Spam Detection - Flask Backend
===================================
Author: SMS Spam Detector Project
Description: Serves the web interface and provides an API endpoint
             to classify SMS messages as Spam or Not Spam using
             a pre-trained Naïve Bayes model.
"""

from flask import Flask, request, jsonify, render_template
import pickle
import os
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ── Download NLTK data (only needed once) ──────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

# ── App Initialization ─────────────────────────────────────────────────────────
app = Flask(__name__)

# ── Load pre-trained model and vectorizer ─────────────────────────────────────
MODEL_PATH      = os.path.join('model', 'spam_model.pkl')
VECTORIZER_PATH = os.path.join('model', 'vectorizer.pkl')

try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    print("✅ Model and vectorizer loaded successfully.")
except FileNotFoundError:
    model      = None
    vectorizer = None
    print("⚠️  Model not found. Please run 'python train_model.py' first.")


# ── Text Preprocessing ────────────────────────────────────────────────────────
stemmer    = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text: str) -> str:
    """
    Clean and normalize raw SMS text.

    Steps:
      1. Lowercase all characters
      2. Remove punctuation and special characters
      3. Tokenize into words
      4. Remove English stopwords
      5. Apply Porter stemming

    Args:
        text (str): Raw SMS message string.

    Returns:
        str: Cleaned and stemmed text ready for vectorization.
    """
    # 1. Lowercase
    text = text.lower()

    # 2. Remove punctuation / special chars (keep only letters & spaces)
    text = re.sub(r'[^a-z\s]', '', text)

    # 3. Tokenize
    tokens = text.split()

    # 4. Remove stopwords + 5. Stem
    tokens = [
        stemmer.stem(word)
        for word in tokens
        if word not in stop_words and len(word) > 1
    ]

    return ' '.join(tokens)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    """Serve the main HTML page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint: classify an SMS message.

    Expects JSON body: { "message": "<sms text>" }

    Returns JSON:
        {
          "result":      "Spam" | "Not Spam",
          "confidence":  <float 0-100>,
          "processed":   "<cleaned text>",
          "is_spam":     <bool>
        }
    """
    # ── Validate request ──────────────────────────────────────────────────────
    if model is None or vectorizer is None:
        return jsonify({
            'error': 'Model not loaded. Run python train_model.py first.'
        }), 503

    data    = request.get_json(silent=True)
    message = (data or {}).get('message', '').strip()

    if not message:
        return jsonify({'error': 'No message provided.'}), 400

    # ── Preprocess ────────────────────────────────────────────────────────────
    processed = preprocess_text(message)

    if not processed:
        return jsonify({'error': 'Message is empty after preprocessing.'}), 400

    # ── Vectorize & Predict ───────────────────────────────────────────────────
    features    = vectorizer.transform([processed])
    prediction  = model.predict(features)[0]          # 'spam' or 'ham'
    proba       = model.predict_proba(features)[0]    # [ham_prob, spam_prob]

    is_spam     = prediction == 'spam'
    # Confidence = probability of the predicted class
    confidence  = round(float(max(proba)) * 100, 2)

    return jsonify({
        'result':     'Spam' if is_spam else 'Not Spam',
        'confidence': confidence,
        'processed':  processed,
        'is_spam':    is_spam
    })


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
