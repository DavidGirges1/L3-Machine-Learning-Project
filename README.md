# L3 Machine Learning Project

Predict delivery time in minutes from order details, classify waste from a photo, and detect spam in raw SMS text.

| Milestone | Status | Outcome |
| --- | --- | --- |
| **1 · Data and preprocessing** | **Complete** | Original data sources, reproducible preprocessing, and fixed train, validation, and test splits. |
| **2 · Train and evaluate models** | **Complete** | All three pairs evaluated their required models and verified that their chosen predictor can reload and accept raw input. |
| **3 · GUI and submission** | **Current** | The shared GUI is available. Complete the combined report and cover sheet, then prepare for the discussion. |

[Repository guidelines](docs/ML-Project-Guidelines.md) · [Repository instructions](AGENTS.md)

## Completed work

| Track and owners | Verified data and features | Held-out test results and GUI model |
| --- | --- | --- |
| [A · Zomato](part_a_numerical/)<br>Asmaa Hesham and Menna | 45,584 orders · 31,908 train / 6,838 validation / 6,838 test · 41 encoded features | Test MAE was **4.81 min** for Linear Regression and **4.26 min** for KNN. KNN with `k=11` won on validation MAE. [Integration](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/18) · [41-feature results](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/19) |
| [B · TrashNet](part_b_images/)<br>David E. Fam and Abdullah Mahmoud | 2,390 images across five classes · 1,673 train / 358 validation / 359 test · 1,812 HOG and color features | Test accuracy was **57.66%** for Logistic Regression and **47.63%** for KNN. Logistic Regression (`C=1`) won on validation macro-F1. K-Means scored **32.31%** mapped accuracy and **0.0116** silhouette. [Full results](part_b_images/MILESTONE_2_RESULTS.md) · [PR #17](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/17) |
| [C · SMS Spam](part_c_text/)<br>Omar Waleed and Ali Morsy | 5,040 cleaned messages · 3,528 train / 756 validation / 756 test · 6,059 TF-IDF terms | Test accuracy was **96.83%** for Logistic Regression and **97.49%** for Linear SVM. Logistic Regression (`C=100`) won the validation spam-F1 tie on validation average precision. [Modeling notebook](part_c_text/SpamModeling.ipynb) · [PR #16](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/16) |

### Run the current notebooks and predictors

Use Python 3.12. The command below installs the current prediction dependencies from the repository root. Each track guide lists its notebook dependencies, data setup, and exact run order.

```bash
python -m pip install -r part_a_numerical/requirements-predictor.txt -r part_b_images/requirements-predictor.txt -r part_c_text/requirements-predictor.txt
```

| Track | Notebook run guide | Model file |
| --- | --- | --- |
| Zomato | [Download the original CSV](part_a_numerical/datasets/README.md), run preprocessing notebooks 01–04, then run KNN and Linear Regression in that order. Use 05 to inspect the prepared splits. | `models/zomato/regressor.joblib` is generated locally by the KNN notebook. Regenerate any older 30-feature artifact before running the GUI. |
| TrashNet | [Run notebooks 01 → 02 → 03](part_b_images/README.md#reproduce-the-data-and-models) to reproduce the results and model. | [`models/trashnet/classifier.joblib`](models/trashnet/classifier.joblib) is on `main`. |
| SMS Spam | [Run SpamModeling.ipynb](part_c_text/README.md#reproduce-the-models) to reproduce preprocessing and both models. The original data is in the repo. | [`models/sms-spam/classifier.joblib`](models/sms-spam/classifier.joblib) is on `main`. |

## Milestone 3 · Deliverables

### 1. One GUI with three tabs

```bash
python -m pip install -r requirements.txt
npm --prefix gui/frontend ci
npm --prefix gui/frontend run build
npm --prefix part_c_text/web ci
npm --prefix part_c_text/web run build
python -m uvicorn gui.app:app
```

Open <http://127.0.0.1:8000>. Review the [Zomato report draft](docs/report/part-a-zomato.md) and [SMS report draft](part_c_text/Report/part-c-sms.pdf) while preparing the combined report.

Run the shared app from the repository root with Python 3.12 and Node 24. Generate the 41-feature Zomato artifact using the Part A guide before predicting on that tab. TrashNet runs the exported weights in the browser and SMS Spam uses the committed Python model. The app loads saved models without training.

| Tab | Input and output | Existing handoff |
| --- | --- | --- |
| Delivery time | Enter order details, including weather, traffic, and number of deliveries. Show the estimate in minutes. Follow the Part A guide for field names, date and time formats, and unknown values. | `part_a_numerical.predict_zomato` → `load_regressor()`, then `predict_minutes(bundle, order)` |
| Waste image | Upload a photo and show one label from cardboard, glass, metal, paper, or plastic. | `part_b_images.predict_trashnet` → `load_classifier()`, then `predict_image(classifier, upload)` |
| SMS spam | Type or paste a message and show `ham` or `spam`. | `part_c_text.predict_sms` → `load_classifier()`, then `predict_sms(classifier, message)` |

- [ ] Each pair connects its tab and tests it with a valid example. Handle missing input, invalid uploads or fields, and a missing model file with a readable message.
- [x] Add the root dependencies and document the shared GUI launch command.
- [ ] From a fresh checkout, follow the data and model setup, launch the GUI, and get a prediction from each tab. Capture one screenshot per tab showing both the input and the prediction.

### 2. One report for all three tracks

- [ ] For each track, include the dataset name and source link, total and split counts, preprocessing decisions, feature types and final dimensions, and the hyperparameters tried, selection metric, and final settings. Add class labels and counts for TrashNet and SMS, and original and resized dimensions for TrashNet.
- [ ] For **Zomato**, include test MAE, RMSE, R², and a predicted-vs-actual plot for each model. Explain the error pattern on short and long deliveries.
- [ ] For **TrashNet**, include both classifiers’ test accuracy, confusion matrices, and per-class precision, recall, and F1. Report the K-Means cluster-to-label mapping, mapped accuracy, and silhouette score. Discuss a common class confusion.
- [ ] For **SMS Spam**, include both classifiers’ test accuracy, confusion matrices, and per-class precision, recall, and F1. Discuss false positives, missed spam, and how the validation tie was resolved.
- [ ] Add the three GUI screenshots and an individual contribution table. Each pair drafts its track section while the GUI is built. Combine the sections into one report after the end-to-end check.

### 3. Submission and discussion

- [ ] Keep all work in the same team repository. Keep permitted small datasets in their track folders and provide original download links for large datasets. Check that a teammate can reproduce the notebooks and run the GUI from this README.
- [ ] Every member commits their own work and follows the course’s academic-integrity rules in §8. Record individual contributions accurately.
- [ ] Complete the official cover sheet when released with faculty name, course name, team number, and each member’s name and student ID. The team leader submits the GitHub repository link via the official form before the discussion.
- [ ] Every member attends and can explain all three tracks, the model choices, the test results, and how the GUI uses the saved predictors. Practice one small live change and explain its effect.
