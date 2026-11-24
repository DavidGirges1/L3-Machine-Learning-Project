"""Shared image preprocessing for the TrashNet notebooks and predictor."""

import numpy as np
from PIL import Image, ImageOps
from skimage.color import rgb2gray
from skimage.feature import hog

IMAGE_SIZE = (128, 128)
FEATURE_COUNT = 1812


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
