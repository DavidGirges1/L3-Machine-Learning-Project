import argparse
from pathlib import Path

import joblib

from .SmsPreprocessing import clean_sms

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "sms-spam" / "classifier.joblib"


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify an SMS message.")
    parser.add_argument("message", help="Raw SMS text")
    args = parser.parse_args()
    classifier = load_classifier()
    try:
        print(predict_sms(classifier, args.message))
    except ValueError as error:
        parser.error(str(error))
