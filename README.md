# Machine Learning Project

One local app estimates delivery time, classifies waste photos and detects SMS spam. See the [project report](docs/report.pdf) for the comparisons, screenshots and team contributions.

## Run the app

Use Python 3.12. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m uvicorn gui.app:app
```

Open <http://127.0.0.1:8000>. The image and SMS models are included. **For delivery time, run Part A below once before starting the app.** The KNN model stores training rows, so its file stays local. The GUI loads saved models and never trains them.

## Run the notebooks

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyter lab
```

Use **Restart Kernel and Run All Cells** for each notebook, in order within each part. The parts are independent.

- **[A · Delivery time](part_a_numerical/)**: Extract [Zomato v1](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset) to `part_a_numerical/datasets/Zomato Dataset.csv`. Run 01 → 02 → 03 → 04 → `05-regression.ipynb`. The last notebook compares Linear Regression and KNN, checks both bonuses (voting and NumPy gradient descent), and saves `models/zomato/regressor.joblib`.
- **[B · Waste photos](part_b_images/)**: Use the [original TrashNet archive](https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-original.zip) (~3.6 GB). Place `dataset-original.zip` in `part_b_images/datasets/`. Run 01 → 02 → 03 to load images, extract features and compare Logistic Regression, KNN and K-Means. The chosen classifier goes to `models/trashnet/classifier.joblib`.
- **[C · SMS](part_c_text/)**: The raw [UCI messages](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) are included. Run `SpamModeling.ipynb` to compare Logistic Regression and Linear SVM and save `models/sms-spam/classifier.joblib`.

Restart the app after regenerating a model.
