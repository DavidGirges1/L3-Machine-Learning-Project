"""Export the trained TrashNet logistic regression weights for browser inference."""

import json
from pathlib import Path

import joblib

GUI_DIR = Path(__file__).resolve().parent
ARTIFACT = GUI_DIR.parents[1] / "models" / "trashnet" / "classifier.joblib"


def main() -> None:
    model = joblib.load(ARTIFACT)
    coefficients = {
        "classes": model.classes_.tolist(),
        "coefficients": model.coef_.round(9).tolist(),
        "intercepts": model.intercept_.round(9).tolist(),
    }
    output = json.dumps(coefficients, separators=(",", ":"))
    (GUI_DIR / "model.json").write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
