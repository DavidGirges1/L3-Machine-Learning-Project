# Part A · Delivery time regression

**Owners** Asmaa Hesham and Menna

Predict delivery time in minutes from the Zomato Delivery Operations Analytics dataset. Version 1 contains 45,584 records and a target column named `Time_taken (min)`.

## Run the preprocessing notebooks

1. Follow the [dataset download instructions](datasets/README.md) and place the original CSV there.
2. Install the dependencies listed under [Milestone 2](#milestone-2--train-and-compare-the-models).
3. Run each notebook in order. Each kernel can start from the repository root or this folder.

| Notebook | Output |
| --- | --- |
| [01 · Numerical cleaning](01-numerical-cleaning.ipynb) | EDA, range checks, distance and cleaned numerical fields |
| [02 · Categorical and temporal cleaning](02-string-data-preprocessing.ipynb) | Validated categories and order-time features |
| [03 · Integration and splitting](03-data-integration-and-splitting.ipynb) | One-to-one join by order ID, seeded 70/15/15 split and training-fitted imputers |
| [04 · Encoding and scaling](04-Encoding-and-Scaling.ipynb) | Training-fitted one-hot encoding and scaling, with aligned features and targets |
| [05 · Dataset inspection](05-dataset-inspection.ipynb) | Split shape, feature consistency and quality checks |

The models use the original submission’s order features, including weather, traffic and the number of deliveries. The GUI accepts those values as inputs. Vehicle condition is recorded as a code from 0 to 3. Keep the generated files in `datasets/processed/`. Use the split CSV files under `datasets/processed/encoded_scaled/` for model comparison.

See the original submissions from [Asmaa](https://github.com/DavidGirges1/L3-Machine-Learning-Project/pull/7) and [Menna and Asmaa](https://github.com/DavidGirges1/L3-Machine-Learning-Project/compare/part-a%2Fasmaa-zomato-initial-eda...part-a%2Fmenna-zomato-cleaning) for their individual commits.

## Milestone 2 · Train and compare the models

In Python 3.12, install the verified versions from the repository root.

```bash
python -m pip install -r part_a_numerical/requirements-predictor.txt jupyterlab matplotlib==3.10.8 seaborn==0.13.2
python -m jupyter lab
```

Run preprocessing notebooks 01–04 in order, then run [KNN-regressor.ipynb](KNN-regressor.ipynb) followed by [Linear-Regression.ipynb](Linear-Regression.ipynb). Both use the fixed 31,908 train, 6,838 validation, and 6,838 test rows and the same 41 encoded features. The KNN notebook selects the handoff model by validation MAE before test evaluation. Both notebooks produce a predicted-vs-actual plot and report test errors.

| Model | Validation MAE (min) | Test MAE (min) | Test RMSE (min) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | 4.8879 | 4.8060 | 6.0443 | 0.5861 |
| KNN Regressor (11 neighbors) | 4.2340 | 4.2602 | 5.4372 | 0.6651 |

Both models tended to overestimate orders that took up to 17 minutes and underestimate those that took more than 34 minutes. KNN had the lower validation MAE and is the GUI predictor.

## Predict from a raw order

Running the KNN notebook generates `models/zomato/regressor.joblib` with the trained regressor, fitted imputers, encoder, scaler and feature order. Generate the file once before running the GUI. The artifact stays local because the KNN estimator stores its fitted feature and target arrays.

Load the artifact once in the GUI and call `predict_minutes(bundle, order)` for each order. The order uses the original field names and the result is a number in minutes. Use `null` for an unknown field to apply the fitted imputer. Dates use `DD-MM-YYYY` and times use local `HH:MM`. The predictor derives the straight-line distance and temporal features.

```python
from part_a_numerical.predict_zomato import load_regressor, predict_minutes

bundle = load_regressor()
minutes = predict_minutes(bundle, {
    "Delivery_person_Age": 28,
    "Delivery_person_Ratings": 4.7,
    "Vehicle_condition": 2,
    "multiple_deliveries": 1,
    "Restaurant_latitude": 19.076,
    "Restaurant_longitude": 72.878,
    "Delivery_location_latitude": 19.096,
    "Delivery_location_longitude": 72.908,
    "Order_Date": "16-05-2026",
    "Time_Orderd": "18:30",
    "Weather_conditions": "Sunny",
    "Road_traffic_density": "Medium",
    "Type_of_order": "Meal",
    "Type_of_vehicle": "motorcycle",
    "Festival": "No",
    "City": "Urban",
})
```

You can also save the same order as JSON and run `python -m part_a_numerical.predict_zomato order.json` from the repository root.

The modeling notebooks preserve the original [KNN submission](https://github.com/DavidGirges1/L3-Machine-Learning-Project/tree/part-a/asmaa-knn-regressor/part_a_numerical) and [Linear Regression submission](https://github.com/DavidGirges1/L3-Machine-Learning-Project/tree/part-a/menna-linear-regression/part_a_numerical), with both models using the shared preprocessing and raw-order predictor.
