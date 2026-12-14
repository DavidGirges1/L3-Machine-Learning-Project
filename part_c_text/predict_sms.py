import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "sms-spam" / "classifier.joblib"


def clean_sms(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)

    # Use spaces so punctuation and numbers don't join two words.
    text = re.sub(r"[\W\d_]+", " ", text)
    return " ".join(word for word in text.split() if word not in ENGLISH_STOP_WORDS)


def load_classifier(artifact_path=DEFAULT_ARTIFACT):
    """Load the fitted SMS estimator, vectorizer, and label encoder."""
    return joblib.load(artifact_path)


def predict_sms(classifier, raw_text):
    """Classify a raw message as ham or spam."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Enter a nonempty SMS message.")

    features = classifier["vectorizer"].transform([clean_sms(raw_text)])
    if features.nnz == 0:
        raise ValueError("No words matched the SMS vocabulary. Try a longer message in English.")

    prediction = classifier["model"].predict(features)
    return str(classifier["label_encoder"].inverse_transform(prediction)[0])
