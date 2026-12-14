# Machine Learning Project

| Dataset | Task | Original source | Notebook |
| --- | --- | --- | --- |
| Zomato | Predict delivery time | [Kaggle](https://www.kaggle.com/datasets/saurabhbadole/zomato-delivery-operations-analytics-dataset). Extract `Zomato Dataset.csv` to `datasets/zomato/`. | [Zomato.ipynb](part_a_numerical/Zomato.ipynb) |
| TrashNet | Classify five waste materials | [Original archive](https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-original.zip) by [Gary Thung and Mindy Yang](https://github.com/garythung/trashnet). The notebook downloads it if needed; allow about 8 GB. | [TrashNet.ipynb](part_b_images/TrashNet.ipynb) |
| SMS Spam Collection | Classify messages as ham or spam | [UCI](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), Almeida and Hidalgo ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The raw file is included. | [SpamModeling.ipynb](part_c_text/SpamModeling.ipynb) |

**Run locally (Python 3.12):** From the repo root, run `python -m pip install -r requirements-notebooks.txt` and `python -m jupyter lab`. Open a notebook and select **Restart Kernel and Run All Cells**. For the GUI, run `python -m uvicorn gui.app:app` and open <http://127.0.0.1:8000>. Run Zomato first to save its model; the TrashNet and SMS models are included. [Report (Word)](docs/report.docx)

## Team contributions

| Member | Work and original commits |
| --- | --- |
| Asmaa Hesham | [Zomato data exploration and cleaning](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/6dc527067852bb6e24b42775801f27092b026f24), [KNN](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/74b76780889101748fba499dfb05facab60f1bdb), [voting ensemble](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/1329576083e877470a42097d695d2c457c2c55f8) and [NumPy gradient descent](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/8e5c1a885e8f647d9fd8a7fe174555a47a4ca8be) |
| Menna | [Zomato categorical and time preprocessing](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/f22a2d559d58779155f1bda48c608c2836f910fb) and [Linear Regression](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/15406213cf1ee8ea55f0f793783a190e76a2f5fb) |
| David E. Fam | [TrashNet data handoff](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/07b81b3cb86c1a9ec9cf00fe798c4499c30c573d), [image models and evaluation](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/def369103c744e853668835775d04f552de8c217), and shared GUI integration |
| Abdullah Mahmoud | [TrashNet image preprocessing and feature extraction](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/bee742f1212df0f6c91d1ea8e0e36548f8a89b91) |
| Omar Waleed | [SMS preprocessing](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/9a5858526c26ce742aa297420a6ed18c0e161321) and [Logistic Regression](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/828e419df87dd81dc0ed39d3a7eec1d7d4746630) |
| Ali Morsy | [SMS cleaning and Linear SVM](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/572a6dfa532a056f88d019962200283fb2a68e54) and [SMS interface](https://github.com/DavidGirges1/L3-Machine-Learning-Project/commit/a84ce785d815017a74f67a50855316bae98f4ba5) |

## Test results

### Zomato

| Model | MAE (min) | RMSE (min) | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | 4.8060 | 6.0443 | 0.5861 |
| KNN (GUI) | 4.2602 | 5.4372 | 0.6651 |
| Voting ensemble | 4.3334 | 5.4673 | 0.6614 |
| NumPy gradient descent | 4.8291 | 6.0745 | 0.5820 |

Validation metric: MAE. The notebook includes predicted-versus-actual plots.

### TrashNet

| Model | Accuracy | Macro F1 | Silhouette |
| --- | ---: | ---: | ---: |
| Logistic Regression | 57.66% | 0.5770 | — |
| Baseline KNN | 47.63% | 0.4688 | — |
| Color-weighted KNN (GUI) | 76.32% | 0.7610 | — |
| K-Means (mapped labels) | 32.31% | 0.2960 | 0.011628 |

Validation metrics: macro F1 for classifiers and silhouette for K-Means. The notebook includes confusion matrices and per-class precision, recall and F1.

### SMS spam

| Model | Accuracy | Spam recall | Spam F1 |
| --- | ---: | ---: | ---: |
| Logistic Regression | 96.83% | 75.58% | 0.844 |
| Linear SVM (GUI) | 97.49% | 81.40% | 0.881 |

Validation metric: spam F1, with average precision for ties. The notebook includes confusion matrices and per-class precision, recall and F1.
