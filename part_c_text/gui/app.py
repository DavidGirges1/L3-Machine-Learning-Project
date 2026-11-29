import math
import sys
from pathlib import Path

import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
PART_DIR = BASE_DIR.parent
sys.path.insert(0, str(PART_DIR))

from SmsPreprocessing import clean_sms

MODEL_PATH = PART_DIR / "models" / "sms-spam" / "linear_svm.joblib"

SAMPLES = {
    "Spam example": "Congratulations! You have won a free prize, call now to claim",
    "Ham example": "Hey, are we still meeting today?",
}

st.set_page_config(page_title="SMS Spam Classifier", page_icon="", layout="wide")


@st.cache_resource(show_spinner="Loading saved model...")
def load_resources():
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    vectorizer = artifact["vectorizer"]
    encoder = artifact["label_encoder"]
    inverse_vocab = {idx: token for token, idx in vectorizer.vocabulary_.items()}
    return model, vectorizer, encoder, inverse_vocab, artifact.get("best_C")


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def predict(text, model, vectorizer, encoder, inverse_vocab, top_k=8):
    cleaned = clean_sms(text)
    features = vectorizer.transform([cleaned])

    decision = float(model.decision_function(features)[0])
    label = encoder.inverse_transform(model.predict(features))[0]

    contributions = []
    row = features.tocoo()
    coef = model.coef_[0]
    for col, value in zip(row.col, row.data):
        contributions.append((inverse_vocab[col], float(value) * float(coef[col])))
    contributions.sort(key=lambda item: item[1], reverse=True)

    spam_tokens = [(t, w) for t, w in contributions if w > 0][:top_k]
    ham_tokens = [(t, w) for t, w in contributions if w < 0]
    ham_tokens.sort(key=lambda item: item[1])
    ham_tokens = ham_tokens[:top_k]

    return {
        "label": label,
        "confidence": sigmoid(abs(decision)),
        "spam_probability": sigmoid(decision),
        "cleaned": cleaned,
        "spam_tokens": spam_tokens,
        "ham_tokens": ham_tokens,
    }


def render_badges(tokens, kind):
    if not tokens:
        st.caption("None")
        return
    bg, fg = ("#fee2e2", "#b91c1c") if kind == "spam" else ("#dcfce7", "#15803d")
    chips = "".join(
        f'<span style="display:inline-block;margin:2px 4px 2px 0;padding:3px 10px;'
        f'border-radius:9999px;background:{bg};color:{fg};font-size:0.85rem;'
        f'font-weight:600;">{token}</span>'
        for token, _ in tokens
    )
    st.markdown(chips, unsafe_allow_html=True)


model, vectorizer, encoder, inverse_vocab, best_c = load_resources()

st.title("SMS Spam Classifier")

if "message" not in st.session_state:
    st.session_state.message = SAMPLES["Spam example"]


def use_sample(text):
    st.session_state.message = text


st.subheader("Message")
cols = st.columns(len(SAMPLES))
for col, (name, text) in zip(cols, SAMPLES.items()):
    col.button(name, on_click=use_sample, args=(text,), use_container_width=True)

message = st.text_area(
    "Type or paste the SMS message",
    key="message",
    height=140,
    placeholder="e.g. Congratulations! You have won a free prize...",
)

predict_clicked = st.button("Predict", type="primary", use_container_width=True)

if predict_clicked:
    if not message.strip():
        st.warning("Please enter a message to classify.")
        st.session_state.pop("result", None)
    else:
        with st.spinner("Classifying..."):
            st.session_state.result = predict(message, model, vectorizer, encoder, inverse_vocab)

result = st.session_state.get("result")
if result:
    is_spam = result["label"] == "spam"
    st.divider()
    left, right = st.columns([1, 2])

    with left:
        if is_spam:
            st.error("SPAM")
        else:
            st.success("HAM")
        st.metric(
            "Confidence",
            f"{result['confidence'] * 100:.1f}%",
            help="Sigmoid of the SVM decision score for the predicted class.",
        )

    with right:
        st.write("**Spam probability**")
        st.progress(min(max(result["spam_probability"], 0.0), 1.0))
        st.caption(
            f"Spam: {result['spam_probability'] * 100:.1f}% · "
            f"Ham: {(1 - result['spam_probability']) * 100:.1f}%"
        )

        with st.expander("Cleaned text seen by the model"):
            st.code(result["cleaned"] or "(empty after cleaning)", language=None)

        st.write("**Words pushing toward SPAM**")
        render_badges(result["spam_tokens"], "spam")
        st.write("**Words pushing toward HAM**")
        render_badges(result["ham_tokens"], "ham")
