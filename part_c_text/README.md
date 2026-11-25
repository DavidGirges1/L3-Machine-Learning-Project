# Part C · SMS spam classification

**Owners** Omar Waleed and Ali Morsy

Classify raw SMS messages as `ham` or `spam` using the UCI SMS Spam Collection. The original data is included in [datasets/](datasets/).

## Reproduce the models

From the repository root in Python 3.12, install the dependencies and open JupyterLab.

```bash
python -m pip install -r part_c_text/requirements-predictor.txt pandas==2.2.3 jupyterlab
python -m jupyter lab
```

Open [SpamModeling.ipynb](SpamModeling.ipynb) and select **Restart Kernel and Run All Cells**. It independently reproduces the preprocessing in [TextPreprocessing.ipynb](TextPreprocessing.ipynb), so a separate preprocessing session is optional. It cleans and deduplicates the original messages, builds the seeded stratified splits (3,528 train, 756 validation, 756 test), and fits the sparse 6,059-term TF-IDF representation on training data only.

The notebook tunes Logistic Regression and Linear SVM by validation spam F1. When both models tie on that metric, it uses validation average precision. Logistic Regression wins that tie and is saved with the fitted vectorizer and label encoder at `models/sms-spam/classifier.joblib`. Both models' test metrics and labeled confusion matrices are in the notebook.

## Predict from raw SMS

Run these commands in a fresh terminal from the repository root. Prediction uses the saved artifact.

```bash
python -m pip install -r part_c_text/requirements-predictor.txt
python -m part_c_text.predict_sms "Congratulations! You have won a free prize"
python -m part_c_text.predict_sms "Hey, are we still meeting today?"
```

The examples return `spam` and `ham`, respectively. For the GUI, import `load_classifier` and `predict_sms` from `part_c_text.predict_sms`. Load the classifier once, then pass it and the raw message to `predict_sms(classifier, message)`.

## Contributions

Omar implemented Logistic Regression tuning and evaluation. Ali implemented Linear SVM tuning, evaluation, and the reusable SMS cleaner.
