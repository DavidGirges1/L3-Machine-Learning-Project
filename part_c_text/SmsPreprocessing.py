import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_sms(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " url ", text)

    # Use spaces so punctuation and numbers don't join two words.
    text = re.sub(r"[\W\d_]+", " ", text)
    return " ".join(word for word in text.split() if word not in ENGLISH_STOP_WORDS)
