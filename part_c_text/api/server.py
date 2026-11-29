import math
import sys
from pathlib import Path

import joblib
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
PART_DIR = BASE_DIR.parent
sys.path.insert(0, str(PART_DIR))

from SmsPreprocessing import clean_sms

MODEL_PATH = PART_DIR / "models" / "sms-spam" / "linear_svm.joblib"
DIST_DIR = PART_DIR / "web" / "dist"

artifact = joblib.load(MODEL_PATH)
MODEL = artifact["model"]
VECTORIZER = artifact["vectorizer"]
ENCODER = artifact["label_encoder"]
BEST_C = artifact.get("best_C")
INVERSE_VOCAB = {index: token for token, index in VECTORIZER.vocabulary_.items()}

app = FastAPI(title="SMS Spam Classifier API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    text: str


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def build_contributions(features, top_k=8):
    row = features.tocoo()
    coefficient = MODEL.coef_[0]
    contributions = [
        (INVERSE_VOCAB[column], float(value) * float(coefficient[column]))
        for column, value in zip(row.col, row.data)
    ]
    contributions.sort(key=lambda item: item[1], reverse=True)

    spam_tokens = [[token, weight] for token, weight in contributions if weight > 0][:top_k]

    ham_tokens = [[token, weight] for token, weight in contributions if weight < 0]
    ham_tokens.sort(key=lambda item: item[1])
    ham_tokens = [[token, weight] for token, weight in ham_tokens[:top_k]]

    return spam_tokens, ham_tokens


@app.get("/api/model-info")
def model_info():
    return {
        "algorithm": "Linear SVM (LinearSVC)",
        "features": "TF-IDF",
        "best_c": BEST_C,
        "vocabulary_size": len(VECTORIZER.vocabulary_),
    }


@app.post("/api/predict")
def predict(payload: PredictRequest):
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Please enter a message to classify.")

    cleaned = clean_sms(payload.text)
    features = VECTORIZER.transform([cleaned])
    decision = float(MODEL.decision_function(features)[0])
    label = ENCODER.inverse_transform(MODEL.predict(features))[0]
    spam_tokens, ham_tokens = build_contributions(features)

    return {
        "label": label,
        "confidence": sigmoid(abs(decision)),
        "spam_probability": sigmoid(decision),
        "cleaned": cleaned,
        "spam_tokens": spam_tokens,
        "ham_tokens": ham_tokens,
    }


if DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=DIST_DIR, html=True), name="static")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
