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

The same split was used for all regression approaches to ensure a fair comparison. The modeling workflow also includes checks for row alignment, unique order IDs, matching feature columns, finite values, and separation between the three subsets.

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

Four regression approaches were implemented and evaluated using the same 41 prepared features:

1. Scikit-learn Linear Regression
2. K-Nearest Neighbors (KNN) Regressor
3. Voting Regressor combining Linear Regression and KNN
4. Linear Regression implemented from scratch using NumPy

The models were trained using the training set, while the validation set was used to compare configurations and select the preferred settings.

The evaluation metrics used were:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted delivery times. Lower values indicate better predictions.
- **Root Mean Squared Error (RMSE):** Measures prediction errors while giving larger errors more weight. Lower values indicate better performance.
- **R-squared (R²):** Measures how much of the variation in the target variable is explained by the model. Higher values indicate a better fit.

Since the target is measured in minutes, MAE and RMSE are also reported in minutes.

### 3.1 Linear Regression

Linear Regression was implemented as a baseline regression model using Scikit-learn.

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

### 3.3 Ensemble Learning — Voting Regressor

After implementing Linear Regression and K-Nearest Neighbors, an ensemble learning approach was introduced to investigate whether combining the predictions of both models could improve delivery-time prediction.

Ensemble Learning is a machine learning technique that combines multiple individual models, often called **base estimators**, to produce a single prediction. The main idea is that different models may capture different patterns in the data, and combining their predictions may result in more balanced or reliable results.

For this experiment, a **Voting Regressor** was implemented using the `VotingRegressor` class from Scikit-learn.

#### Base Models

The ensemble combines the two previously developed regression models:

- **Linear Regression:** Captures linear relationships between the input features and delivery time.
- **KNN Regressor (k=11):** Predicts delivery time based on the average target values of the 11 nearest observations in the training data.

These models were selected because they use different approaches to learning relationships in the dataset. Linear Regression learns a global linear relationship, while KNN uses local similarities between observations.

#### How the Voting Regressor Works

The Voting Regressor combines the predictions generated by its base estimators by calculating their average.

Since no custom weights were specified, both models contribute equally to the final prediction.

The ensemble prediction is calculated as:

\[
\hat{y}_{ensemble} =
\frac{\hat{y}_{LR}+\hat{y}_{KNN}}{2}
\]

Where:

- \(\hat{y}_{LR}\) represents the prediction from Linear Regression.
- \(\hat{y}_{KNN}\) represents the prediction from the KNN Regressor.
- \(\hat{y}_{ensemble}\) represents the final predicted delivery time.

For example, if Linear Regression predicts 30 minutes and KNN predicts 26 minutes, the Voting Regressor produces a prediction of 28 minutes.

#### Implementation

Both base models were initialized using their selected configurations and trained on the same training dataset.

A Voting Regressor was then created with the two estimators:

- Linear Regression with `fit_intercept=True`.
- KNN Regressor with `n_neighbors=11`.

The ensemble was fitted using the training data and evaluated using the same validation and test sets as the individual models. This ensured that the comparison was based on identical data splits.

#### Validation Results

The validation results were:

| Model | MAE (min) | RMSE (min) | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 4.8763 | 6.1276 | 0.5846 |
| KNN (k=11) | **4.2397** | **5.4399** | **0.6726** |
| Voting Regressor | 4.3813 | 5.5323 | 0.6614 |

The Voting Regressor performed better than Linear Regression across all three metrics. However, it did not outperform KNN, which achieved the lowest MAE and RMSE and the highest R².

#### Test Results

After the validation comparison, the ensemble was evaluated on the held-out test set:

| Metric | Voting Regressor |
| --- | ---: |
| MAE | 4.3299 minutes |
| RMSE | 5.4619 minutes |
| R² | 0.6620 |

These results show that the ensemble achieved better performance than Linear Regression on the test set. However, KNN remained the strongest individual model.

#### Discussion

The experiment demonstrates that combining multiple models does not automatically guarantee better performance. Although Linear Regression and KNN capture relationships differently, averaging their predictions did not improve upon the KNN model alone.

One possible explanation is that KNN already captures useful local patterns in the dataset, while averaging its predictions with Linear Regression introduces some additional error.

Nevertheless, the Voting Regressor provided a useful comparison and demonstrated how an ensemble can combine different regression approaches into one prediction system.

Based on the final test results, KNN with 11 neighbors remained the preferred model for the Zomato delivery-time prediction application.

### 3.4 Linear Regression from Scratch Using NumPy

As an additional implementation, Linear Regression was developed from scratch using NumPy without relying on Scikit-learn for model training.

The objective was to understand the mathematical operations behind Linear Regression and implement the optimization process manually using Batch Gradient Descent.

#### Mathematical Approach

The model uses the following linear prediction equation:

\[
\hat{y}=Xw+b
\]

Where:

- \(X\) represents the input feature matrix.
- \(w\) represents the weights assigned to the input features.
- \(b\) represents the bias.
- \(\hat{y}\) represents the predicted delivery time.

Mean Squared Error (MSE) was used as the cost function to measure the difference between actual and predicted values:

\[
J(w,b)=\frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2
\]

The objective is to minimize this cost function by adjusting the weights and bias.

#### Batch Gradient Descent

Batch Gradient Descent was implemented to optimize the model parameters. It calculates the gradients using the entire training dataset and updates the weights and bias iteratively.

The gradients are calculated as follows:

\[
\frac{\partial J}{\partial w}=\frac{2}{n}X^T(\hat{y}-y)
\]

\[
\frac{\partial J}{\partial b}=\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)
\]

The parameters are updated using:

\[
w=w-\alpha\frac{\partial J}{\partial w}
\]

\[
b=b-\alpha\frac{\partial J}{\partial b}
\]

Where \(\alpha\) represents the learning rate, which controls the size of each parameter update.

#### Implementation Details

The implementation was created as a Python class using NumPy. It follows these steps:

1. Initialize the weights and bias to zero.
2. Calculate predictions using the current parameters.
3. Calculate the difference between predicted and actual values.
4. Compute the gradients for the weights and bias.
5. Update the parameters using Gradient Descent.
6. Repeat the process for the specified number of epochs.

The model was trained using the following configuration:

| Parameter | Value |
| --- | ---: |
| Learning Rate | 0.01 |
| Number of Epochs | 5,000 |
| Optimization Algorithm | Batch Gradient Descent |
| Initial Weights | 0 |
| Initial Bias | 0 |
| Number of Features | 41 |

During training, the MSE decreased from approximately 778.65 to 37.09, showing that the optimization process successfully reduced the training error.

#### Training and Evaluation

The model was evaluated on the training, validation, and test sets using manually implemented evaluation metrics in NumPy.

The results were:

| Dataset | MAE (min) | RMSE (min) | R² |
| --- | ---: | ---: | ---: |
| Training | 4.8368 | 6.0899 | 0.5762 |
| Validation | 4.8920 | 6.1514 | 0.5814 |
| Test | 4.8220 | 6.0567 | 0.5844 |

The test results were then compared with the original Scikit-learn Linear Regression implementation.

| Metric | NumPy From Scratch | Scikit-learn |
| --- | ---: | ---: |
| MAE | 4.8220 | **4.8010** |
| RMSE | 6.0567 | **6.0302** |
| R² | 0.5844 | **0.5880** |

The two implementations achieved very similar results, with Scikit-learn performing slightly better.

The differences were:

- MAE difference: approximately 0.0211 minutes.
- RMSE difference: approximately 0.0265 minutes.
- R² difference: approximately 0.0036.

These small differences are expected because the two implementations use different optimization approaches. Scikit-learn's Linear Regression uses a least-squares solver, while the from-scratch implementation relies on iterative Batch Gradient Descent.

The results of Gradient Descent also depend on the learning rate and number of epochs, which affect how closely the parameters approach the optimal solution.

Overall, the implementation successfully reproduced Linear Regression using NumPy and demonstrated the mathematical operations behind the algorithm, including prediction, error calculation, gradient computation, and parameter updates.

---

## 4. Model Evaluation and Comparison

After selecting the model configurations using validation data, all four approaches were evaluated and compared on the held-out test set.

The test set was not used during model tuning.

### 4.1 Final Model Comparison

The comparison includes the original Scikit-learn Linear Regression, NumPy Linear Regression from scratch, KNN Regressor, and Voting Regressor.

**Validation and Test Results**

| Model | Validation MAE (min) | Test MAE (min) | Test RMSE (min) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression (Scikit-learn) | 4.8763 | 4.8010 | 6.0302 | 0.5880 |
| Linear Regression (NumPy From Scratch) | 4.8920 | 4.8220 | 6.0567 | 0.5844 |
| KNN Regressor (k=11) | **4.2397** | **4.2576** | **5.4338** | **0.6655** |
| Voting Regressor | 4.3813 | 4.3299 | 5.4619 | 0.6620 |

The results show that KNN with 11 neighbors achieved the best overall performance among the evaluated approaches.

**Comparison of the four approaches**

- **KNN Regressor:** Achieved the lowest test MAE and RMSE and the highest R². This indicates that it produced the most accurate predictions among the evaluated models.
- **Voting Regressor:** Improved upon Linear Regression by combining its predictions with those of KNN. However, it did not outperform KNN individually.
- **Scikit-learn Linear Regression:** Served as the baseline model and performed slightly better than the NumPy implementation.
- **NumPy Linear Regression from Scratch:** Produced results very close to the Scikit-learn implementation, demonstrating that the algorithm was successfully implemented using manual Gradient Descent.

The two Linear Regression implementations had very similar performance. The small differences are mainly related to the optimization methods used.

**Overall conclusion**

The comparison demonstrates that combining models does not necessarily guarantee better performance. Although the Voting Regressor improved upon the Linear Regression baseline, KNN alone achieved the strongest results.

Therefore, KNN with 11 neighbors remained the preferred model for the Zomato delivery-time prediction application.

The NumPy implementation was also successful as an additional educational implementation, providing a practical demonstration of the mathematical foundations of Linear Regression.

### 4.2 Predicted vs. Actual Plots

Predicted-versus-actual scatter plots were generated to visually examine the prediction performance of the evaluated models.

The plots compare the actual delivery times with the values predicted by each model. A dashed 45-degree reference line represents perfect predictions.

Points closer to this line indicate smaller prediction errors, while points farther away indicate larger differences between predicted and actual values.

**Scikit-learn Linear Regression — Predicted vs. Actual**

![Linear Regression predicted vs. actual plot](figures/zomato-linear-regression-predicted-vs-actual.png)

**KNN Regressor — Predicted vs. Actual**

![KNN predicted vs. actual plot](figures/zomato-knn-predicted-vs-actual.png)

The same type of comparison can also be used to visualize the NumPy Linear Regression and Voting Regressor predictions on the test set.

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

The comparison shows that KNN with 11 neighbors is the strongest model for this regression task.

It achieved the lowest validation MAE among the tested KNN configurations and outperformed the other evaluated approaches on the held-out test set in MAE, RMSE, and R².

The Voting Regressor also demonstrated that combining different models can improve performance over an individual baseline. However, the ensemble did not outperform KNN alone.

The NumPy Linear Regression implementation produced results close to the Scikit-learn implementation, demonstrating that the model could be reproduced using manually implemented Batch Gradient Descent.

The results also demonstrate the importance of preprocessing for distance-based algorithms. Numerical scaling was particularly important for KNN because features with different numerical ranges could otherwise affect the distance calculation disproportionately.

However, the residual analysis reveals a limitation shared by the two models examined in detail. They tend to overestimate shorter delivery times and underestimate longer ones. This indicates that predictions at the extremes of the target distribution are less accurate than predictions around the middle.

Other limitations include:

- **Straight-line distance:** The calculated distance represents geographical separation rather than the actual road distance or travel route.
- **Extreme delivery times:** The evaluated models have difficulty accurately predicting unusually short and unusually long deliveries.
- **Feature limitations:** The available dataset may not contain every factor affecting delivery duration, such as real-time traffic changes, restaurant preparation delays, or unexpected events.
- **Model assumptions:** Linear Regression represents relationships through a linear equation, while KNN depends on the similarity of observations in the feature space. Neither approach guarantees accurate predictions for every order.
- **Ensemble performance:** Combining models does not always improve prediction accuracy, as demonstrated by the Voting Regressor results.

For these reasons, the predicted delivery time should be treated as an estimate rather than a guaranteed delivery duration.

Despite these limitations, KNN provides the best overall performance among the evaluated approaches and was therefore selected for the application.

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

**1. Run the preprocessing notebooks in the following order:**

- `01-numerical-cleaning.ipynb`
- `02-string-data-preprocessing.ipynb`
- `03-data-integration-and-splitting.ipynb`
- `04-Encoding-and-Scaling.ipynb`

**2. Run `KNN-regressor.ipynb` to:**

- Load and verify the prepared feature matrices.
- Evaluate the selected KNN configurations.
- Select the best number of neighbors using validation MAE.
- Evaluate the selected model on the test set.
- Save the fitted KNN model and prediction artifacts.

**3. Run `Linear-Regression.ipynb` to:**

- Evaluate the Linear Regression configurations.
- Select the preferred intercept setting using validation results.
- Evaluate the selected model on the test set.
- Compare the Linear Regression and KNN results.

**4. Run `Ensemble-Learning.ipynb` to:**

- Load the prepared training, validation, and test datasets.
- Initialize Linear Regression and KNN using their selected configurations.
- Train the Voting Regressor using both base models.
- Evaluate the ensemble using validation and test data.
- Compare the ensemble results with the individual models.

**5. Run `Linear-Regression-from-Scratch.ipynb` to:**

- Load the same prepared feature matrices.
- Implement Linear Regression using NumPy.
- Train the model using Batch Gradient Descent.
- Monitor the MSE during training.
- Calculate MAE, RMSE, and R² manually.
- Compare its results with the Scikit-learn Linear Regression implementation.

The notebooks use the same fixed train/validation/test split of 31,908, 6,838, and 6,838 orders, respectively, with the same 41 encoded features.

The preprocessing and modeling implementations are available in the [Part A numerical project directory](../../part_a_numerical/), and the complete preprocessing workflow is described in the [Part A README](../../part_a_numerical/README.md).

---

## 8. Conclusion

This part of the project developed and evaluated four regression approaches for predicting food delivery duration using the Zomato Delivery Operations Analytics dataset.

The original data was cleaned and transformed through missing-value handling, feature engineering, categorical encoding, and numerical scaling. The resulting dataset contained 41 features and was divided into training, validation, and test subsets.

Scikit-learn Linear Regression was implemented as a baseline model, while KNN was evaluated using different neighbor counts. A Voting Regressor was then introduced to investigate whether combining the predictions of Linear Regression and KNN could improve performance.

Additionally, Linear Regression was implemented from scratch using NumPy and Batch Gradient Descent to demonstrate the mathematical operations behind the algorithm.

The final test evaluation showed that KNN with 11 neighbors outperformed the other evaluated approaches in MAE, RMSE, and R². Although the Voting Regressor improved upon the Linear Regression baseline, it did not achieve better performance than KNN alone.

The NumPy implementation achieved results close to Scikit-learn Linear Regression, demonstrating that the algorithm could be implemented independently while maintaining similar predictive performance.

Based on the overall evaluation, KNN with 11 neighbors was selected for integration into the Zomato GUI predictor.

Although the evaluated models still show limitations when predicting unusually short or long deliveries, the results demonstrate that the selected KNN model provides the strongest overall estimate of delivery time for this dataset.