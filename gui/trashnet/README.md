# TrashNet GUI

Run `python -m http.server 8000 --directory gui/trashnet` from the project root and visit <http://localhost:8000>. Select or drop a JPG or PNG, then select **Classify image**. The app returns one of the five trained labels. Inference runs locally in the browser without training or an upload endpoint.

This standalone Part B view can be opened while the shared app is under development. Browser inference uses the checked-in logistic-regression weights from `models/trashnet/classifier.joblib` and reproduces its 128 × 128 Lanczos preprocessing, HOG features, and RGB histograms. Browser image decoding and color handling can differ from Pillow, and transparent images are composited on white.

After changing the trained artifact, install Part B's predictor requirements and run `python gui/trashnet/export_model.py` from the project root to refresh `model.json`.
