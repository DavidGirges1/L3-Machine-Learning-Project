# Part A — Zomato Delivery-Time Regression

## 1. Dataset Description

This part of the project focuses on predicting food delivery time using the **Zomato Delivery Operations Analytics** dataset (Version 1), obtained from [Kaggle](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset).

The original dataset contains **45,584 orders** and 20 columns. Each record represents a food delivery order and includes information about the delivery person, restaurant and delivery locations, order characteristics, weather conditions, traffic density, and delivery duration.

The target variable for this regression task is `Time_taken (min)`, which represents the actual delivery duration in minutes. Since the target is continuous, the problem is treated as a supervised regression task.

### 1.1 Train, Validation, and Test Split

The dataset was divided into three fixed, non-overlapping subsets using a 70/15/15 split.

| Split | Number of orders | Purpose |
| --- | ---: | --- |
| Training | 31,908 | Fit preprocessing transformations and train the regression models |
| Validation | 6,838 | Compare model configurations and select the best settings |
| Test | 6,838 | Evaluate the selected models on unseen data |
| **Total** | **45,584** | |

The same split was used for both regression models to ensure a fair comparison. The modeling workflow also includes checks for row alignment, unique order IDs, matching feature columns, finite values, and separation between the three subsets.

The test set was kept separate during model selection to provide an independent evaluation of the final models.

---

## 2. Data Preprocessing and Feature Engineering

The preprocessing workflow is documented in the [Part A README](../../part_a_numerical/README.md) and implemented through the following notebooks:

- [01 — Numerical Cleaning](../../part_a_numerical/01-numerical-cleaning.ipynb)
- [02 — Categorical and Temporal Cleaning](../../part_a_numerical/02-string-data-preprocessing.ipynb)
- [03 — Data Integration and Splitting](../../part_a_numerical/03-data-integration-and-splitting.ipynb)
- [04 — Encoding and Scaling](../../part_a_numerical/04-Encoding-and-Scaling.ipynb)

The preprocessing stage was necessary to prepare the original dataset for machine learning, handle missing or invalid values, and transform the raw columns into a consistent numerical representation.

### 2.1 Data Validation and Missing Values

Numerical and categorical columns were checked against their expected ranges and allowed values.

Invalid or unavailable values were treated as missing rather than being considered valid observations. Appropriate imputation strategies were then applied:

- Numerical missing values were handled using the selected numerical imputation strategies.
- Categorical missing values were handled using categorical imputation strategies.
- Imputation objects were fitted using the training data only.

The fitted imputers were reused for the validation set, test set, and future prediction inputs. This prevents information from the validation or test sets from influencing the preprocessing parameters learned during training.

### 2.2 Distance and Time Feature Engineering

Additional features were derived from the original columns to provide the models with more useful information.

**Distance calculation**

The geographical coordinates of the restaurant and delivery location were used to calculate the straight-line distance between them. This feature was stored as `distance_km`.

It provides an estimate of the geographical separation between the restaurant and the customer.

**Time-related features**

The original order date and order time were used to derive:

- `order_hour`: The hour at which the order was placed.
- `day_of_week`: The day of the week.
- `time_of_day`: A categorical representation of the ordering period.
- `is_weekend`: A binary feature indicating whether the order was placed on a weekend.

These features allow the models to consider possible relationships between delivery duration and ordering time.

### 2.3 Numerical Feature Scaling

Six numerical features were selected for scaling:

1. `Delivery_person_Age`
2. `Delivery_person_Ratings`
3. `Vehicle_condition`
4. `multiple_deliveries`
5. `distance_km`
6. `order_hour`

A `StandardScaler` was fitted on the training data and then applied to the validation and test sets using the same learned parameters.

Standardization transforms numerical features so that they have approximately zero mean and unit variance.

This is particularly important for K-Nearest Neighbors because it relies on distance calculations. Without scaling, features with larger numerical ranges could have a disproportionate influence on the distance between observations.

### 2.4 Categorical Feature Encoding

Categorical variables cannot be directly used by the regression algorithms in their original text form. Therefore, a `OneHotEncoder` was used to transform the categorical features into numerical binary columns.

The encoded variables include:

- `Weather_conditions`
- `Road_traffic_density`
- `Type_of_order`
- `Type_of_vehicle`
- `Festival`
- `City`
- `day_of_week`
- `time_of_day`

The encoder uses `handle_unknown="ignore"` to prevent transformation errors when a category appears during validation, testing, or prediction but was not encountered during training.

The `is_weekend` feature was retained as a binary 0/1 variable.

### 2.5 Final Feature Set

After preprocessing, encoding, and scaling, the final design matrix contains **41 features**:

| Feature type | Number of features |
| --- | ---: |
| Scaled numerical features | 6 |
| One-hot encoded categorical features | 34 |
| Binary features | 1 |
| **Total** | **41** |

The resulting feature matrices have the following dimensions:

| Split | Feature matrix shape |
| --- | --- |
| Training | 31,908 × 41 |
| Validation | 6,838 × 41 |
| Test | 6,838 × 41 |

The target variable and order ID were kept outside the input feature matrix.

Final validation checks confirmed that the prepared feature matrices contain no missing or infinite values and that the feature order is consistent across all three subsets.

---

## 3. Model Development and Tuning

Two regression algorithms were implemented and evaluated using the same 41 prepared features:

1. Linear Regression
2. K-Nearest Neighbors (KNN) Regressor

The models were trained using the training set, while the validation set was used to compare configurations and select the preferred settings.

The evaluation metrics used were:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted delivery times. Lower values indicate better predictions.
- **Root Mean Squared Error (RMSE):** Measures prediction errors while giving larger errors more weight. Lower values indicate better performance.
- **R-squared (R²):** Measures how much of the variation in the target variable is explained by the model. Higher values indicate a better fit.

Since the target is measured in minutes, MAE and RMSE are also reported in minutes.

### 3.1 Linear Regression

Linear Regression was implemented as a baseline regression model.

It estimates the relationship between the input features and delivery time by fitting a linear equation:

\[
\hat{y} = \beta_0 + \beta_1x_1 + \beta_2x_2 + \cdots + \beta_nx_n
\]

Where:

- \(\hat{y}\) represents the predicted delivery time.
- \(x_1, x_2, \ldots, x_n\) represent the input features.
- \(\beta_0\) is the intercept.
- \(\beta_1, \beta_2, \ldots, \beta_n\) are the learned coefficients.

The `fit_intercept` parameter was evaluated using two configurations:

- `fit_intercept=True`
- `fit_intercept=False`

Both configurations produced identical validation metrics at the reported precision.

| fit_intercept | Validation MAE (min) | Validation RMSE (min) | Validation R² |
| --- | ---: | ---: | ---: |
| True | 4.8763 | 6.1276 | 0.5846 |
| False | 4.8763 | 6.1276 | 0.5846 |

The implementation selected `fit_intercept=True`.

The model was trained on the training set, and its validation performance was used before evaluating the final configuration on the held-out test set.

### 3.2 K-Nearest Neighbors (KNN) Regressor

K-Nearest Neighbors is a distance-based regression algorithm. Instead of learning a single linear equation, it predicts the target value of a new observation by identifying the closest observations in the training data.

For regression, the prediction is calculated as the average target value of the selected nearest neighbors.

The main hyperparameter evaluated was `n_neighbors`, represented by \(k\).

Four configurations were tested:

- \(k=3\)
- \(k=5\)
- \(k=11\)
- \(k=21\)

The validation results were:

| Number of neighbors (k) | Validation MAE (min) | Validation RMSE (min) | Validation R² |
| ---: | ---: | ---: | ---: |
| 3 | 4.5178 | 5.8740 | 0.6183 |
| 5 | 4.3541 | 5.6305 | 0.6493 |
| **11** | **4.2397** | 5.4399 | 0.6726 |
| 21 | 4.2528 | **5.4367** | **0.6730** |

The selection criterion was validation MAE.

Although \(k=21\) achieved slightly better RMSE and R² values, \(k=11\) achieved the lowest MAE. Since MAE was the primary metric selected for model tuning, **\(k=11\) was chosen as the final KNN configuration**.

This configuration was also selected for the Zomato GUI predictor.

The KNN notebook saves the fitted estimator and the required preprocessing objects so that the model can be reused for predictions without fitting the transformations again.

---

## 4. Model Evaluation and Comparison

After selecting the model configurations using validation data, both models were evaluated on the held-out test set.

The test set was not used during model tuning.

### 4.1 Final Test Results

| Model | Validation MAE (min) | Test MAE (min) | Test RMSE (min) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression (`fit_intercept=True`) | 4.8763 | 4.8010 | 6.0302 | 0.5880 |
| KNN Regressor (`k=11`) | **4.2397** | **4.2576** | **5.4338** | **0.6655** |

KNN achieved better performance across all three test metrics.

Compared with Linear Regression:

- KNN reduced the test MAE by approximately **0.54 minutes**.
- KNN reduced the test RMSE by approximately **0.60 minutes**.
- KNN achieved a higher R², indicating that it explained a larger proportion of the variation in delivery time.

The KNN test MAE of approximately 4.26 minutes means that its predictions differed from the actual delivery times by about 4.26 minutes on average, when measured using absolute error.

Its test R² of approximately 0.6655 indicates that the model explains about 66.6% of the variation in delivery time on the held-out test set.

Based on these results, KNN with 11 neighbors was selected as the better-performing model for the Zomato delivery-time prediction application.

### 4.2 Predicted vs. Actual Plots

Predicted-versus-actual scatter plots were generated for both models to visually examine their prediction performance.

The plots compare the actual delivery times with the values predicted by each model. A dashed 45-degree reference line represents perfect predictions.

Points closer to this line indicate smaller prediction errors, while points farther away indicate larger differences between predicted and actual values.

**Linear Regression — Predicted vs. Actual**

![Linear Regression predicted vs. actual plot](figures/zomato-linear-regression-predicted-vs-actual.png)

**KNN Regressor — Predicted vs. Actual**

![KNN predicted vs. actual plot](figures/zomato-knn-predicted-vs-actual.png)

### 4.3 Residual Analysis

Residual analysis was used to examine how prediction errors behave across different actual delivery-time ranges.

The residual was calculated as:

\[
\text{Residual} = \text{Actual Delivery Time} - \text{Predicted Delivery Time}
\]

Therefore:

- A negative residual indicates that the predicted delivery time was higher than the actual time (overestimation).
- A positive residual indicates that the predicted delivery time was lower than the actual time (underestimation).

The test observations were grouped according to their actual delivery-time ranges.

**Linear Regression residual analysis**

| Actual delivery-time range | Mean residual (min) |
| --- | ---: |
| 10–17 | −5.4220 |
| 17–23 | −2.4618 |
| 23–28 | +0.6258 |
| 28–34 | +1.9939 |
| 34–54 | +5.6516 |

**KNN residual analysis**

| Actual delivery-time range | Mean residual (min) |
| --- | ---: |
| 10–17 | −4.8868 |
| 17–23 | −1.9095 |
| 23–28 | +1.3272 |
| 28–34 | +2.1623 |
| 34–54 | +5.2368 |

Both models show a similar pattern:

- For shorter deliveries, the residuals are negative, meaning the models tend to overestimate delivery time.
- For longer deliveries, the residuals are positive, meaning the models tend to underestimate delivery time.
- Predictions around the middle of the delivery-time range are generally better calibrated.

This suggests that both models tend to predict values closer to the middle of the target distribution rather than fully capturing unusually short or unusually long delivery times.

KNN shows slightly smaller mean residual magnitudes at the two extreme ranges in this evaluation, although the pattern remains present.

---

## 5. Discussion and Limitations

The comparison shows that KNN with 11 neighbors is the stronger model for this regression task.

It achieved the lowest validation MAE among the tested KNN configurations and outperformed Linear Regression on the held-out test set in MAE, RMSE, and R².

The results also demonstrate the importance of preprocessing for distance-based algorithms. Numerical scaling was particularly important for KNN because features with different numerical ranges could otherwise affect the distance calculation disproportionately.

However, the residual analysis reveals a limitation shared by both models. They tend to overestimate shorter delivery times and underestimate longer ones. This indicates that predictions at the extremes of the target distribution are less accurate than predictions around the middle.

Other limitations include:

- **Straight-line distance:** The calculated distance represents geographical separation rather than the actual road distance or travel route.
- **Extreme delivery times:** Both models have difficulty accurately predicting unusually short and unusually long deliveries.
- **Feature limitations:** The available dataset may not contain every factor affecting delivery duration, such as real-time traffic changes, restaurant preparation delays, or unexpected events.
- **Model assumptions:** Linear Regression represents relationships through a linear equation, while KNN depends on the similarity of observations in the feature space. Neither approach guarantees accurate predictions for every order.

For these reasons, the predicted delivery time should be treated as an estimate rather than a guaranteed delivery duration.

Despite these limitations, KNN provides the better overall performance among the two evaluated models and was therefore selected for the application.

---

## 6. GUI Implementation

The Zomato delivery-time predictor was integrated into the shared project application through a dedicated Zomato tab.

The application uses the saved prediction functionality exposed by `part_a_numerical.predict_zomato`.

The trained model bundle is loaded once and reused for subsequent predictions. For each submitted order, the application calls:

`predict_minutes(bundle, order)`

The prediction function receives the raw order information, applies the same fitted preprocessing transformations used during model training, and returns the estimated delivery duration in minutes.

The input fields follow the original dataset column names and include information such as:

- Delivery-person age and rating.
- Vehicle condition and number of multiple deliveries.
- Restaurant and delivery-location coordinates.
- Order date and time.
- Weather conditions and road-traffic density.
- Order type and vehicle type.
- Festival status and city.

Dates are provided in `DD-MM-YYYY` format, and times are provided in `HH:MM` format. Unknown or unavailable values are passed as `None` so that the fitted imputation process can handle them consistently.

The application uses the selected KNN predictor for the Zomato delivery-time prediction.

**Zomato GUI — Delivery-Time Predictor**

![Zomato GUI screenshot](figures/zomato-gui.png)

---

## 7. Reproduction Instructions

The following steps describe the order in which the preprocessing and modeling workflow can be reproduced.

1. Run the preprocessing notebooks in the following order:
   - `01-numerical-cleaning.ipynb`
   - `02-string-data-preprocessing.ipynb`
   - `03-data-integration-and-splitting.ipynb`
   - `04-Encoding-and-Scaling.ipynb`

2. Run `KNN-regressor.ipynb` to:
   - Load and verify the prepared feature matrices.
   - Evaluate the selected KNN configurations.
   - Select the best number of neighbors using validation MAE.
   - Evaluate the selected model on the test set.
   - Save the fitted KNN model and prediction artifacts.

3. Run `Linear-Regression.ipynb` to:
   - Evaluate the Linear Regression configurations.
   - Select the preferred intercept setting using validation results.
   - Evaluate the selected model on the test set.
   - Compare the Linear Regression and KNN results.

The notebooks use the same fixed train/validation/test split of 31,908, 6,838, and 6,838 orders, respectively, with the same 41 encoded features.

The preprocessing and modeling implementations are available in the [Part A numerical project directory](../../part_a_numerical/), and the complete preprocessing workflow is described in the [Part A README](../../part_a_numerical/README.md).

---

## 8. Conclusion

This part of the project developed and evaluated two regression models for predicting food delivery duration using the Zomato Delivery Operations Analytics dataset.

The original data was cleaned and transformed through missing-value handling, feature engineering, categorical encoding, and numerical scaling. The resulting dataset contained 41 features and was divided into training, validation, and test subsets.

Linear Regression was implemented as a baseline model, while KNN was evaluated using different neighbor counts. Based on validation MAE, KNN with 11 neighbors was selected.

The final test evaluation confirmed that KNN outperformed Linear Regression across MAE, RMSE, and R². Therefore, the KNN model was selected for integration into the Zomato GUI predictor.

Although both models still show limitations when predicting unusually short or long deliveries, the results demonstrate that the selected KNN model provides a stronger overall estimate of delivery time for this dataset.