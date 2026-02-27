import joblib
import os

base_dir = os.path.dirname(os.path.abspath(__file__))

def _load(filename):
    path = os.path.join(base_dir, filename)
    if not os.path.exists(path):
        print(f"WARNING: Model file not found: {path}")
        return None
    obj = joblib.load(path)
    print(f"Loaded: {filename}")
    return obj

# ── Intent Classification ──────────────────────────────────────────
model          = _load("logistic_regression_model.pkl")
le             = _load("label_encoder.pkl")
tfidf_vectorizer = _load("tfidf_vectorizer.pkl")

# ── Spam Detection ────────────────────────────────────────────────
spam_model     = _load("spam_model.pkl")
spam_le        = _load("spam_label_encoder.pkl")
spam_tfidf     = _load("spam_tfidf_vectorizer.pkl")

# ── Sentiment Analysis ────────────────────────────────────────────
sentiment_model = _load("sentiment_model.pkl")
sentiment_le    = _load("sentiment_label_encoder.pkl")
sentiment_tfidf = _load("sentiment_tfidf_vectorizer.pkl")

# ── Priority Classification ───────────────────────────────────────
priority_model = _load("priority_model.pkl")
priority_le    = _load("priority_label_encoder.pkl")
priority_tfidf = _load("priority_tfidf_vectorizer.pkl")

print("All models loaded successfully.")