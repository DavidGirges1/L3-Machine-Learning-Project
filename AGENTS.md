# Course project instructions

These instructions apply throughout the repository. Read the [professor’s original Machine Learning Project Guidelines](docs/ML-Project-Guidelines.pdf) for the full requirements. See [README.md](README.md) for team assignments and deadlines.

## Academic integrity · PDF §8

- The professor prohibits AI tools from writing submitted project code. When assisting with coursework, explain concepts and error messages so students can write and revise their own preprocessing, notebooks, models, evaluation, and GUI.
- The course prohibits copying code from other teams, previous projects, and online notebooks, and sharing project code with other teams. Students may use official library documentation, course material, and TA help.
- Each student commits their own work throughout the project and must be able to explain and modify their work during the discussion. Every member attends and should understand all three parts.

## Data and evaluation · PDF §§3–5

- Use the original data released by the source. Pre-organized class folders are acceptable. Students do the applicable preprocessing themselves and justify the steps they apply or skip. California Housing, MNIST, and scikit-learn’s `load_digits` are excluded.
- Each dataset needs training, validation, and test sets. Cross-validation on the training data may replace a fixed validation set. Use stratified classification splits and fix random seeds for splits and models where supported.
- Fit learned preprocessing on training data only, including inside each training fold when using cross-validation. Choose hyperparameters on validation data or through training cross-validation. Reserve the test set for the final evaluation.
- **Part A · Numerical.** At least 1,000 rows and a continuous target. Summarize statistics, histograms, and correlations. Handle missing values, encode categories, and scale features as appropriate. Compare Linear Regression and KNN Regressor and tune at least one hyperparameter. Report test MAE, RMSE, R², and a predicted-vs-actual plot for each model.
- **Part B · Images.** Use three to five roughly balanced classes with at least 100 images each. Select and name five classes when the source has more than five. Resize images to a fixed size, normalize pixel values, and extract features such as flattened pixels, HOG, color histograms, or PCA. Tune at least one hyperparameter per model. For Logistic Regression and KNN Classifier, report test accuracy, a confusion matrix, and per-class precision, recall, and F1. Run K-Means separately, map each cluster to its majority true label using training data, and report the mapping, accuracy, and Silhouette score. Explain how clustering differs from supervised classification.
- **Part C · Text.** Use at least 1,000 labeled texts. Lowercase and address punctuation, numbers, stopwords, and HTML tags where applicable. Use Bag of Words or TF-IDF and record vocabulary size. Tune at least one hyperparameter per model. For Logistic Regression and Linear SVM, report test accuracy, a confusion matrix, and per-class precision, recall, and F1.

## Submission · PDF §§2, 3, 6–7

- Provide a GUI for numerical inputs, image uploads, and typed text. It must load saved models for prediction without retraining.
- Keep one repository for the team. Store small datasets in their part folders when redistribution is allowed and link to downloads for large datasets. Document how to install dependencies, run each notebook, and launch the GUI.
- Write one report covering all three parts. For each part, include source, sample and split counts, class counts where applicable, original and resized image dimensions for images, preprocessing decisions, feature types and dimensions, hyperparameters tried and selected, test metrics, and an explanation of model performance and errors. Include GUI screenshots showing each tab making a prediction and a contribution table.
- Complete the cover sheet with faculty and course names, team number, student names, and IDs. The team leader submits the repository link using the course submission form before discussion.
