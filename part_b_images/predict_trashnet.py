"""Load the saved TrashNet classifier and preprocess photos for prediction."""

import sys
from pathlib import Path
from typing import BinaryIO

import joblib
import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray
from skimage.feature import hog

IMAGE_SIZE = (128, 128)
FEATURE_COUNT = 1812
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "models" / "trashnet" / "classifier.joblib"
)


def normalize_image(image: Image.Image) -> np.ndarray:
    oriented = ImageOps.exif_transpose(image).convert("RGB")
    resized = oriented.resize(IMAGE_SIZE, resample=Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float32) / 255.0


def extract_features(rgb_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the 1,764 HOG values and 48 normalized RGB histogram bins."""
    hog_features = hog(
        rgb2gray(rgb_image),
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )

    histograms = []
    for channel in range(3):
        pixels = rgb_image[:, :, channel]
        counts, _ = np.histogram(pixels, bins=16, range=(0, 1))
        histograms.append(counts / pixels.size)

    return hog_features, np.concatenate(histograms)


def image_features(image: Image.Image) -> np.ndarray:
    return np.concatenate(extract_features(normalize_image(image))).astype(np.float32)


def weight_colors(features, weight):
    """Give rare colors more influence without changing the HOG features."""
    adjusted = features.copy()
    # Each row ends with 16 histogram bins for red, green and blue.
    adjusted[:, -48:] = weight * np.sqrt(features[:, -48:])
    return adjusted


# The saved classifier still imports weight_colors from the old module.
sys.modules.setdefault("part_b_images.trashnet_features", sys.modules[__name__])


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
