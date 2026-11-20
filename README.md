# L3 Machine Learning Project

Three pairs are building models for delivery-time prediction, waste-image classification, and SMS spam detection. A shared GUI will use the saved predictors.

| Milestone | Status | Deliverable |
| --- | --- | --- |
| **1 · Data and preprocessing** | **Done** | Dataset access instructions, reproducible preprocessing, and verified train/validation/test splits are on `main`. |
| **2 · Train and evaluate models** | **Current** | Compare the required models, report held-out results, and save one reloadable predictor per track. |
| **3 · GUI and submission** | Upcoming | Connect the three predictors to one GUI and complete the report and submission. |

## Milestone 2 · Start here

| Track | Pair | Required models | Task and definition of done |
| --- | --- | --- | --- |
| [A · Zomato delivery time](part_a_numerical/) | Asmaa Hesham and Menna | Linear Regression, KNN Regressor | [Part A issue #undefined](https://github.com/DavidGirges1/L3-Machine-Learning-Project/issues/12) |
| [B · TrashNet waste images](part_b_images/) | David E. Fam and Abdullah Mahmoud | Logistic Regression, KNN Classifier, and a separate K-Means evaluation | [Part B issue #undefined](https://github.com/DavidGirges1/L3-Machine-Learning-Project/issues/13) |
| [C · SMS spam detection](part_c_text/) | Omar Waleed and Ali Morsy | Logistic Regression, Linear SVM | [Part C issue #undefined](https://github.com/DavidGirges1/L3-Machine-Learning-Project/issues/14) |

1. **Open your pair's issue.** It lists individual responsibilities, the input files, models, tuning settings to try, required metrics, and the definition of done. All three pairs can start in parallel.
2. **Reproduce your preprocessing** from the linked track folder. Fit on the training split, pick settings and the handoff model on validation, and run test evaluation after those choices are fixed.
3. **Prepare your handoff.** Add a reproducible modeling notebook, a short results summary, and one saved predictor with its preprocessing. Reload it in a fresh session and make a prediction using the kind of input the GUI will receive.
4. **Open a PR into `main`.** Start from current `main`, link the issue, and ask your partner to review. Each teammate commits under their own GitHub account. Teammates with read access push to their fork and open a PR from there.

## Milestone 1 · Verified results

| Track | Preprocessing verified on original data | Merged |
| --- | --- | --- |
| Zomato | 45,584 orders, 30 features, and training-fitted imputation, encoding, and scaling. | [PR #10](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/10) |
| TrashNet | 2,390 images across five classes, stratified splits, and 1,812 HOG and color features per image. | [PR #11](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/11) |
| SMS Spam | 5,040 usable messages after cleaning and deduplication, with a 6,059-term TF-IDF vocabulary fitted on training data. | [PR #9](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/9) |

## Course submission

The final repository includes notebook run instructions, `requirements.txt`, the shared `gui/`, and saved predictors under `models/`. The report covers all three parts, GUI screenshots, and individual contributions. The team completes the cover sheet and the team leader submits the repository link.

[Professor's project guidelines](docs/ML-Project-Guidelines.pdf) · [Repository instructions](AGENTS.md)
