import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_modeling_splits(data_path):
    """Load the verified Milestone 1 feature, target, and ID files together."""
    splits = []
    feature_columns = None
    for name, size in (("train", 31908), ("validation", 6838), ("test", 6838)):
        features = pd.read_csv(data_path / f"X_{name}.csv")
        target = pd.read_csv(data_path / f"y_{name}.csv")
        ids = pd.read_csv(data_path / f"{name}_IDs.csv")["ID"]
        imputed = pd.read_csv(data_path.parent / f"{name}_imputed.csv", usecols=["ID", "Time_taken (min)"])
        assert features.shape == (size, 30), (name, features.shape)
        assert not {"ID", "Time_taken (min)"}.intersection(features.columns)
        assert np.isfinite(features.to_numpy(dtype=float)).all()
        assert ids.is_unique and ids.equals(imputed["ID"]), name
        assert target["Time_taken (min)"].equals(imputed["Time_taken (min)"]), name
        if feature_columns is not None:
            assert feature_columns.equals(features.columns), name
        feature_columns = features.columns
        splits.append((features, target, ids))
    train, validation, test = (set(split[2]) for split in splits)
    assert not (train & validation or train & test or validation & test)
    return splits


def tune_linear_regression(X_train, y_train, X_validation, y_validation):
    """Keep the original Linear Regression validation comparison."""
    candidates = {}
    rows = []
    for fit_intercept in (True, False):
        candidate = LinearRegression(fit_intercept=fit_intercept)
        candidate.fit(X_train, y_train)
        prediction = candidate.predict(X_validation)
        rows.append({
            "fit_intercept": fit_intercept,
            "Validation_MAE_minutes": mean_absolute_error(y_validation, prediction),
            "Validation_RMSE_minutes": np.sqrt(mean_squared_error(y_validation, prediction)),
            "Validation_R2": r2_score(y_validation, prediction),
        })
        candidates[fit_intercept] = candidate

    results = pd.DataFrame(rows).sort_values("Validation_MAE_minutes", kind="stable").reset_index(drop=True)
    return candidates[bool(results.loc[0, "fit_intercept"])], results
