# Part B: Waste photos

The five materials are cardboard, glass, metal, paper and plastic. The [saved classifier](../models/trashnet/classifier.joblib) works without the dataset. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m part_b_images.predict_trashnet path/to/photo.jpg
```

## Reproduce the results

Install [the notebook requirements](../requirements-notebooks.txt) and run `python -m jupyter lab`. Run these in order:

1. [01](01_trashnet_data_loading.ipynb) loads the [original TrashNet photos](datasets/README.md) and saves the image list.
2. [02](02_trashnet_data_loading.ipynb) makes the stratified splits, resizes and normalizes each image, then saves the edge and color features.
3. [03](03_trashnet_modeling.ipynb) compares the two classifiers and K-Means. It saves the classifier with the highest validation macro-F1 for the app.

David E. Fam worked on loading the photos, modeling and prediction. Abdullah Mahmoud handled the splits and feature extraction.
