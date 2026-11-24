"""Load the saved TrashNet classifier and predict from an image without training."""

import argparse
from pathlib import Path
from typing import BinaryIO

import joblib
from PIL import Image

from .trashnet_features import image_features

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "trashnet" / "classifier.joblib"
)


def load_classifier(model_path: str | Path = DEFAULT_MODEL_PATH):
    """Load a trusted artifact produced by the TrashNet modeling notebook."""
    return joblib.load(model_path)


def predict_image(classifier, image: str | Path | BinaryIO | Image.Image) -> str:
    """Classify a file path, binary upload, or PIL image."""
    if isinstance(image, Image.Image):
        features = image_features(image)
    else:
        with Image.open(image) as opened_image:
            features = image_features(opened_image)

    return str(classifier.predict(features.reshape(1, -1))[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to a supported image file.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    print(predict_image(load_classifier(args.model), args.image))


if __name__ == "__main__":
    main()
