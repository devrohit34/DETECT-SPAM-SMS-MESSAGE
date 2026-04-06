# 📱 SMS Spam Detector — Naïve Bayes

A beginner-friendly, fully working web application that classifies SMS messages
as **Spam** or **Not Spam** using a Naïve Bayes model trained on the UCI SMS
Spam Collection dataset.

---

## 🗂️ Project Structure

```
sms_spam_detector/
├── app.py               ← Flask web server (API + routes)
├── train_model.py       ← One-time model training script
├── requirements.txt     ← Python dependencies
├── README.md            ← You are here
│
├── data/                ← Dataset folder (auto-created)
│   └── SMSSpamCollection   ← Raw dataset (downloaded automatically)
│
├── model/               ← Saved model artefacts (auto-created)
│   ├── spam_model.pkl      ← Trained MultinomialNB classifier
│   └── vectorizer.pkl      ← Fitted TF-IDF vectorizer
│
├── static/
│   ├── css/style.css    ← Stylesheet (dark industrial UI)
│   └── js/app.js        ← Frontend JavaScript
│
└── templates/
    └── index.html       ← Main HTML page (Jinja2 template)
```

---

## ⚙️ Requirements

| Tool        | Version     |
|-------------|-------------|
| Python      | 3.8+        |
| pip         | latest      |

---

## 🚀 Quick Start (Step-by-Step)

### 1. Clone / Download the project

```bash
# If using git
git clone <repo-url>
cd sms_spam_detector

# Or simply unzip the downloaded folder and cd into it
```

### 2. Create a virtual environment (recommended)

```bash
# Create
python -m venv venv

# Activate — macOS / Linux
source venv/bin/activate

# Activate — Windows (Command Prompt)
venv\Scripts\activate.bat

# Activate — Windows (PowerShell)
venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python train_model.py
```

This will:
- Auto-download the SMS Spam Collection dataset (if not found in `data/`)
- Preprocess all 5,572 messages
- Train a MultinomialNB classifier with TF-IDF features
- Print evaluation metrics (accuracy, precision, recall, F1)
- Save `model/spam_model.pkl` and `model/vectorizer.pkl`

Expected output metrics:
```
Accuracy  : ~0.974
Precision : ~0.981
Recall    : ~0.923
F1-Score  : ~0.951
```

### 5. Run the web application

```bash
python app.py
```

Open your browser and visit: **http://localhost:5000**

---

## 🖥️ Using the App

1. **Type** or **paste** an SMS message into the text box
2. Or click one of the **sample message** buttons
3. Click **Analyse Message** (or press `Ctrl + Enter`)
4. View the result:
   - 🚨 **Spam** — the message is likely spam
   - ✅ **Not Spam** — the message appears legitimate
5. Expand **"View preprocessing details"** to see the cleaned text

---

## 🧠 How the Model Works

```
Raw SMS
  │
  ▼ Lowercase all characters
  ▼ Remove punctuation, digits, special chars
  ▼ Tokenize (split into words)
  ▼ Remove English stopwords (NLTK)
  ▼ Porter stemming (reduce words to root form)
  │
Cleaned text
  │
  ▼ TF-IDF Vectorization (top 5,000 features, unigrams + bigrams)
  │
Feature vector
  │
  ▼ MultinomialNB  →  P(spam|text) vs P(ham|text)
  │
Prediction + Confidence
```

### Why Naïve Bayes?

- **Fast** — extremely low inference time
- **Works great with text** — especially with TF-IDF features
- **Interpretable** — based on simple probability theory
- **Good with small datasets** — doesn't overfit easily

---

## 🌐 API Reference

The Flask app exposes a single prediction endpoint:

### `POST /predict`

**Request body (JSON):**
```json
{
  "message": "Congratulations! You've won a FREE iPhone!"
}
```

**Success response (200):**
```json
{
  "result":     "Spam",
  "confidence": 98.7,
  "processed":  "congratul won free iphon",
  "is_spam":    true
}
```

**Error response (400 / 503):**
```json
{
  "error": "No message provided."
}
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `Model not found` error | Run `python train_model.py` first |
| Dataset download fails | Manually download from [Kaggle](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset) and place `SMSSpamCollection` in `data/` |
| NLTK errors | Run `python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"` |
| Port 5000 in use | Change port in `app.py`: `app.run(port=5001)` |
| macOS AirPlay conflict on 5000 | Use `app.run(port=8080)` |

---

## 📊 Dataset

- **Source**: [UCI ML Repository — SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- **Also on Kaggle**: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
- **Size**: 5,572 messages (4,825 ham · 747 spam)
- **Format**: Tab-separated (`label\tmessage`)

---

## 📚 Key Libraries

| Library | Purpose |
|---------|---------|
| `flask` | Web framework |
| `scikit-learn` | ML model (MultinomialNB) + TF-IDF |
| `nltk` | Stopword removal + stemming |
| `pandas` | Dataset loading |
| `pickle` | Model serialisation |

---

## 🎓 Learning Outcomes

After studying this project you will understand:

1. **Text preprocessing** — why cleaning text matters for NLP
2. **TF-IDF** — how term frequency-inverse document frequency works
3. **Bayes' theorem** applied to document classification
4. **Train/test split** and classification metrics
5. **Flask REST API** design
6. **Frontend ↔ Backend** communication via `fetch`

---

*Built as an educational project demonstrating Naïve Bayes text classification.*
