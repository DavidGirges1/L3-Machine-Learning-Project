# Part A: delivery time

Asmaa Hesham and Menna used [Zomato Delivery Operations Analytics, version 1](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset) to predict delivery time in minutes.

1. Put the original `Zomato Dataset.csv` in `part_a_numerical/datasets/`.
2. From the repository root, run `python -m pip install -r requirements-notebooks.txt` and `python -m jupyter lab`.
3. Run all cells in notebooks **01 → 02 → 03 → 04 → 05**. They clean numbers and categories, split the data, fit the preprocessing and compare the models.

The [regression notebook](05-regression.ipynb) saves `models/zomato/regressor.joblib` for the GUI. Run it before the first prediction if that file is missing. Only `requirements.txt` is needed for prediction.

KNN with 11 neighbors had the lowest validation MAE. On 6,838 test orders, it missed by **4.26 minutes** on average. Voting averaged the two predictions. Its error (4.33 minutes) was lower than Linear Regression’s (4.81) but higher than KNN’s (4.26). Both models tended to miss in the same direction on very short and long trips, so averaging did not cancel those errors. The NumPy model (4.83) came close to scikit-learn after 5,000 gradient steps.

The bonus sections use Asmaa’s [voting](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/1329576083e877470a42097d695d2c457c2c55f8) and [NumPy](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/8e5c1a885e8f647d9fd8a7fe174555a47a4ca8be) work with the same split as the base models.
