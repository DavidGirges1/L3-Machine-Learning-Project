import re
import string

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stop_words = ENGLISH_STOP_WORDS


def clean_sms(text):

    text = text.lower()

    text = re.sub(r"<[^>]+>", " ", text)

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " url ",
        text
    )

    text = text.translate(
        str.maketrans(
            dict.fromkeys(string.punctuation, " ")
        )
    )

    text = re.sub(r"\d+", " ", text)

    text = " ".join(
        word
        for word in re.findall(r"\w+", text)
        if word not in stop_words
    )

    return text