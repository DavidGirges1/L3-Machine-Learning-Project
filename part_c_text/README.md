# Part C · SMS spam classification

**Owners** Omar Waleed and Ali Morsy

Classify SMS messages as spam or ham using the UCI SMS Spam Collection. The source contains 5,574 messages, including 4,827 ham and 747 spam.

## Dataset and preprocessing milestone

Follow the [dataset placement instructions](datasets/README.md). Document text cleaning choices for lowercasing, punctuation, numbers, stopwords, and HTML tags. Extract Bag of Words or TF-IDF features. Fit the vocabulary on training data and record its size. Keep the preprocessing notebook and its run instructions in this folder.

## Model comparison

Compare Logistic Regression and Linear SVM using a stratified split. Tune at least one hyperparameter per model on validation data. Report test accuracy, a confusion matrix, and per-class precision, recall, and F1.

## Run preprocessing

Install JupyterLab, pandas and scikit-learn, then open [TextPreprocessing.ipynb](TextPreprocessing.ipynb) and run all cells. The source file is already in `datasets/`.

The notebook lowercases messages, strips HTML, replaces URLs with a token, and removes punctuation, numbers and English stopwords. It removes empty messages and conflicting labels after normalization, then keeps each normalized message in a single split. Both split stages are seeded and stratified. The notebook reports the split sizes and TF-IDF vocabulary size and exposes the fitted vectorizer and feature matrices for the modeling stage.
