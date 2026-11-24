# Part B · TrashNet waste classification

Milestone 1 acquires the original photos and builds fixed stratified splits. Milestone 2 compares Logistic Regression and KNN, evaluates K-Means, and provides a saved classifier for the GUI.

## Reproduce the data and models

1. From the repository root in a Python 3.12 environment, install the [notebook dependencies](requirements-data.txt) and the [predictor dependencies](requirements-predictor.txt).

   ```bash
   python -m pip install -r part_b_images/requirements-data.txt -r part_b_images/requirements-predictor.txt
   python -m jupyter lab
   ```

2. Run [01_trashnet_data_loading.ipynb](01_trashnet_data_loading.ipynb) to download or load the original archive and build the manifest. See the [source data instructions](datasets/README.md) and [acquisition handoff](HANDOFF.md). The original images and generated data stay local.
3. Run [02_trashnet_data_loading.ipynb](02_trashnet_data_loading.ipynb) to create `datasets/processed/trashnet_features.npz` in this folder. This builds the fixed splits of 1,673 train, 358 validation, and 359 test images. The 1,812 features per image come from HOG and RGB histograms after EXIF orientation correction, conversion to RGB, resizing to 128 × 128, and normalization.
4. Run [03_trashnet_modeling.ipynb](03_trashnet_modeling.ipynb) to reproduce the [Milestone 2 results](MILESTONE_2_RESULTS.md) and regenerate the classifier. The notebook also verifies that a fresh Python process can reload the classifier and predict a held-out original photo.

## Run a prediction

The [saved classifier](../models/trashnet/classifier.joblib) is ready to run on a local image. For inference alone, install the predictor dependencies and run this from the repository root.

```bash
python -m pip install -r part_b_images/requirements-predictor.txt
python -m part_b_images.predict_trashnet path/to/photo.jpg
```

For the GUI, import `load_classifier` and `predict_image` from `part_b_images.predict_trashnet`. Call `load_classifier()` once, then pass the fitted classifier and an image path, binary file-like upload, or PIL image to `predict_image`. The return value is one of `cardboard`, `glass`, `metal`, `paper`, or `plastic`.

## Contributions

- **Milestone 1.** David E. Fam handled original data acquisition. Abdullah Mahmoud built the stratified split and image preprocessing.
- **Milestone 2.** David took ownership of the TrashNet modeling, evaluations, and predictor handoff. The implementation was generated with AI assistance.
