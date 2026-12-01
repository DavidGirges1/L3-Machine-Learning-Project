"""Serve the validation-selected SMS classifier and its feature contributions."""

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from part_c_text.SmsPreprocessing import clean_sms
from part_c_text.predict_sms import load_classifier

DIST_DIR = Path(__file__).resolve().parents[1] / "web" / "dist"
app = FastAPI(title="SMS spam classification API")


class PredictRequest(BaseModel):
    text: str


@lru_cache(maxsize=1)
def load_model():
    artifact = load_classifier()
    vocabulary = artifact["vectorizer"].vocabulary_
    return artifact, {index: token for token, index in vocabulary.items()}


@app.post("/api/predict")
def predict(payload: PredictRequest):
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Please enter a message to classify.")

    try:
        artifact, vocabulary = load_model()
    except (OSError, KeyError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="Restore the saved SMS classifier using the Part C README.",
        ) from error

    cleaned = clean_sms(payload.text)
    model = artifact["model"]
    encoder = artifact["label_encoder"]
    features = artifact["vectorizer"].transform([cleaned])
    class_names = list(encoder.inverse_transform(model.classes_))
    probabilities = model.predict_proba(features)[0]
    chosen = int(probabilities.argmax())
    spam = class_names.index("spam")
    direction = 1 if spam == 1 else -1
    row = features.tocoo()
    contributions = [
        (vocabulary[column], float(value * model.coef_[0, column] * direction))
        for column, value in zip(row.col, row.data)
    ]
    spam_tokens = sorted((item for item in contributions if item[1] > 0), key=lambda item: -item[1])[:8]
    ham_tokens = sorted((item for item in contributions if item[1] < 0), key=lambda item: item[1])[:8]
    return {
        "label": class_names[chosen],
        "confidence": float(probabilities[chosen]),
        "spam_probability": float(probabilities[spam]),
        "cleaned": cleaned,
        "spam_tokens": spam_tokens,
        "ham_tokens": ham_tokens,
    }


if DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="sms-standalone")
