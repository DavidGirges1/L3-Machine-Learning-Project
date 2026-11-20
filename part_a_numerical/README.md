# Part A · Delivery time regression

**Owners** Asmaa Hesham and Menna

Predict delivery time in minutes from the Zomato Delivery Operations Analytics dataset. The source CSV has 45,584 records and a target column named `Time_taken (min)`.

## Dataset and preprocessing milestone

Follow the [dataset placement instructions](datasets/README.md). Record the dataset source and version. Summarize the target and features with descriptive statistics, histograms, and correlations. Document the missing-value treatment, categorical encoding, and scaling you use. Keep the preprocessing notebook and its run instructions in this folder.

Use only features available at the point where a delivery-time prediction would be made. Fit learned preprocessing on training data.

## Model comparison

Compare Linear Regression and KNN Regressor. Tune at least one hyperparameter on validation data, such as the number of neighbors. On the final test set, report MAE, RMSE, R², and a predicted-vs-actual plot for each model.

## Work-in-progress handoff (Asmaa → Menna)

- **Asmaa Hesham (initial EDA completed):** Added the Zomato CSV and `01-numerical-cleaning.ipynb`, which inspects sample rows, column types, dimensions, descriptive statistics, missing values, and duplicated rows. The notebook currently does **not** clean or train a model.
- **Menna (next):** Continue in a separate branch from `part-a/asmaa-zomato-initial-eda`. Implement and document data quality checks, missing-value strategies, outlier handling, categorical encoding and appropriate scaling, with train-only fit for learned preprocessing. Submit a PR back into the shared branch for review.

### Reproduce the current EDA

Keep the original CSV at `part_a_numerical/datasets/Zomato Dataset.csv`. Install `pandas`, `numpy`, `matplotlib`, `seaborn` and Jupyter, then open `part_a_numerical/01-numerical-cleaning.ipynb` from either the repository root or the `part_a_numerical/` folder. The notebook checks both working-directory layouts.

**Note:** The CSV is included here to preserve Asmaa's current work; confirm source redistribution terms before final public submission.
