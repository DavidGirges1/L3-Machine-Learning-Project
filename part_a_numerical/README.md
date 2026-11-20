# Part A · Delivery time regression

**Owners** Asmaa Hesham and Menna

Predict delivery time in minutes from the Zomato Delivery Operations Analytics dataset. Version 1 contains 45,584 records and a target column named `Time_taken (min)`.

## Run the preprocessing notebooks

1. Follow the [dataset download instructions](datasets/README.md) and place the original CSV there.
2. Install JupyterLab, pandas, NumPy, Matplotlib, Seaborn, scikit-learn and joblib.
3. Run each notebook in order. Each kernel can start from the repository root or this folder.

| Notebook | Output |
| --- | --- |
| [01 · Numerical cleaning](01-numerical-cleaning.ipynb) | EDA, range checks, distance and cleaned numerical fields |
| [02 · Categorical and temporal cleaning](02-string-data-preprocessing.ipynb) | Validated categories and order-time features |
| [03 · Integration and splitting](03-data-integration-and-splitting.ipynb) | One-to-one join by order ID, seeded 70/15/15 split and training-fitted imputers |
| [04 · Encoding and scaling](04-Encoding-and-Scaling.ipynb) | Training-fitted one-hot encoding and scaling, with aligned features and targets |
| [05 · Dataset inspection](05-dataset-inspection.ipynb) | Split shape, feature consistency and quality checks |

The prediction point is dispatch. The feature set excludes weather, traffic and multiple deliveries because the source does not establish when those measurements were available. Vehicle condition is recorded as a code from 0 to 3. Keep the generated files in `datasets/processed/`. Use the split CSV files under `datasets/processed/encoded_scaled/` for model comparison.

See the original submissions from [Asmaa](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/7) and [Menna and Asmaa](https://github.com/DavidGirges1/L3-Machine-Learning-Project/compare/part-a%2Fasmaa-zomato-initial-eda...part-a%2Fmenna-zomato-cleaning) for their individual commits.

## Model comparison

Compare Linear Regression and KNN Regressor. Tune at least one hyperparameter on validation data, such as the number of neighbors. On the final test set, report MAE, RMSE, R², and a predicted-vs-actual plot for each model.
