# Part A · Delivery time regression

**Owners** Asmaa Hesham and Menna

Predict delivery time in minutes from the Zomato Delivery Operations Analytics dataset. The source CSV has 45,584 records and a target column named `Time_taken (min)`.

## Dataset and preprocessing milestone

Follow the [dataset placement instructions](datasets/README.md). Record the dataset source and version. Summarize the target and features with descriptive statistics, histograms, and correlations. Document the missing-value treatment, categorical encoding, and scaling you use. Keep the preprocessing notebook and its run instructions in this folder.

Use only features available at the point where a delivery-time prediction would be made. Fit learned preprocessing on training data.

## Model comparison

Compare Linear Regression and KNN Regressor. Tune at least one hyperparameter on validation data, such as the number of neighbors. On the final test set, report MAE, RMSE, R², and a predicted-vs-actual plot for each model.
