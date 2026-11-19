# Part B · Waste image classification

**Owners** David E. Fam and Abdullah Mahmoud

Classify waste as paper, glass, plastic, metal, or cardboard. Exclude the general trash class from the project. The authors list 594 paper, 501 glass, 482 plastic, 410 metal, and 403 cardboard images. Confirm the counts in the original archive during preprocessing. [TrashNet source](https://github.com/garythung/trashnet)

## Dataset and preprocessing milestone

Follow the [original image download instructions](datasets/README.md). Record class counts and original dimensions. Resize to a consistent size, normalize pixels, and document the extracted features and their dimensions. Keep the preprocessing notebook and its run instructions in this folder.

## Model comparison

Compare Logistic Regression and KNN Classifier using a stratified split. Tune at least one hyperparameter per model on validation data. Report test accuracy, a confusion matrix, and per-class precision, recall, and F1. Evaluate K-Means separately with a training-derived cluster-to-label mapping, accuracy, and the Silhouette score. Explain how clustering differs from supervised classification.

## Data acquisition notebook — David → Abdallah

Run [01_trashnet_data_loading.ipynb](01_trashnet_data_loading.ipynb) to download the **original** image archive, check class counts and image readability, and generate a local `datasets/image_manifest.csv` for Abdallah's preprocessing. Install packages from [requirements-data.txt](requirements-data.txt) and follow the step-by-step [handoff guide](HANDOFF.md). Source photos are intentionally Git-ignored. No preprocessing or modeling is done in this notebook.
