# Part C: SMS spam

Omar Waleed worked on Logistic Regression. Ali Morsy worked on Linear SVM and the SMS cleaner.

The original [UCI SMS Spam Collection](datasets/README.md) is included. From the project root with Python 3.12:

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyter lab
```

Run [SpamModeling.ipynb](SpamModeling.ipynb) from top to bottom to inspect and clean the data, tune both models, and compare them on the test set. The notebook saves the validation winner, TF-IDF vectorizer and label encoder in `models/sms-spam/classifier.joblib`.

To use the saved model without training:

```bash
python -m pip install -r requirements.txt
python -m part_c_text.predict_sms "Congratulations! You have won a free prize"
python -m part_c_text.predict_sms "Hey, are we still meeting today?"
```

The first message returns `spam` and the second `ham` (normal). A message with no words in the training vocabulary prompts you to try another example.
