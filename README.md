# L3 Machine Learning Project

Six students, working in three pairs, will build and compare models for delivery-time prediction, waste-image classification, and SMS spam detection. A shared GUI will use the saved models to make predictions.

## Team and project responsibilities

| Part | Pair | Goal and models | Dataset folder |
| --- | --- | --- | --- |
| [A · Numerical regression](part_a_numerical/) | Asmaa Hesham and Menna | Predict Zomato delivery time in minutes with Linear Regression and KNN Regressor. | [`part_a_numerical/datasets/`](part_a_numerical/datasets/) |
| [B · Image classification](part_b_images/) | David E. Fam and Abdullah Mahmoud | Classify original TrashNet images as paper, glass, plastic, metal, or cardboard. Compare Logistic Regression and KNN Classifier and evaluate K-Means clustering separately. | [`part_b_images/datasets/`](part_b_images/datasets/) |
| [C · Text classification](part_c_text/) | Omar Waleed and Ali Morsy | Classify UCI SMS messages as spam or ham with Logistic Regression and Linear SVM. | [`part_c_text/datasets/`](part_c_text/datasets/) |

Each pair owns dataset sourcing, preprocessing, model comparison, and reporting for its part. Each student commits their own contributions under their GitHub account throughout the project.

## Team deadline · Friday, November 20, 2026

- [ ] **Asmaa and Menna** add the original Zomato CSV or its download instructions and complete numerical EDA and preprocessing.
- [ ] **David and Abdullah** prepare the five classes from the original TrashNet images, share the download and extraction instructions, and complete image preprocessing and feature extraction.
- [ ] **Omar and Ali** add the original UCI SMS data or its download instructions and complete text cleaning and feature extraction.

Keep original source files in the part’s `datasets/` folder. Commit small files when the source terms permit redistribution. Share the source link and local placement instructions for large files. Keep preprocessing work and its explanation in the owning part’s folder so a teammate can reproduce it.

## Working together on GitHub

1. Start from the latest `main` and create a branch for your task, such as `part-a/numerical-preprocessing`. If you have read access, push your branch to your fork.
2. Make focused commits for your own work and open a pull request targeting `main`. Include the data source, what you changed, and how to reproduce your checks.
3. Ask your partner to review the changes before merging. Coordinate shared files such as this README and the GUI across all three pairs.

## Course guidelines and final deliverables

Read the [professor’s original PDF](docs/ML-Project-Guidelines.pdf) for the full rubric. The [agent instructions](AGENTS.md) summarize the requirements, including the academic integrity rule that students must write their own project code.

For final submission, the team will add notebook run instructions, Python dependencies in `requirements.txt`, a shared `gui/`, and saved models in `models/`. The report will cover all three parts, GUI screenshots, and individual contributions. The team leader submits the repository link and the team completes the cover sheet.
