# TrashNet Milestone 2 results

The original dataset contributed 2,390 RGB images across cardboard (403), glass (501), metal (410), paper (594), and plastic (482). The project excluded the general trash class. The source images were 3,264 × 2,448 or 4,032 × 3,024 pixels. Milestone 1 produced fixed stratified splits of 1,673 training, 358 validation, and 359 test images. Each image was resized to 128 × 128 and represented by 1,764 HOG values and 48 normalized RGB histogram bins.

## Validation and model selection

Each candidate was fitted on the training split. Validation macro-F1 gave equal weight to all five classes. Logistic Regression with `C=1` was selected for the GUI because it had the highest validation macro-F1.

| Model | Setting | Validation macro-F1 |
| --- | --- | ---: |
| Logistic Regression | `C=0.1` | 0.5756 |
| Logistic Regression | **`C=1`** | **0.5889** |
| Logistic Regression | `C=10` | 0.5547 |
| KNN | `k=3` | 0.4665 |
| KNN | **`k=5`** | **0.4669** |
| KNN | `k=11` | 0.4303 |
| KNN | `k=21` | 0.3913 |

## Held-out test results

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Logistic Regression (`C=1`) | **57.66%** | **0.5770** |
| KNN (`k=5`) | 47.63% | 0.4688 |

| Class | Test images | Logistic precision | Logistic recall | Logistic F1 | KNN precision | KNN recall | KNN F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 60 | 0.6607 | 0.6167 | 0.6379 | 0.3453 | 0.8000 | 0.4824 |
| Glass | 75 | 0.4615 | 0.4800 | 0.4706 | 0.6190 | 0.3467 | 0.4444 |
| Metal | 62 | 0.5667 | 0.5484 | 0.5574 | 0.5122 | 0.3387 | 0.4078 |
| Paper | 89 | 0.6437 | 0.6292 | 0.6364 | 0.6522 | 0.5056 | 0.5696 |
| Plastic | 73 | 0.5641 | 0.6027 | 0.5828 | 0.4559 | 0.4247 | 0.4397 |

### Logistic Regression confusion matrix

Rows are true labels. Columns are predicted labels.

| True label | Cardboard | Glass | Metal | Paper | Plastic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 37 | 5 | 7 | 7 | 4 |
| Glass | 6 | 36 | 7 | 13 | 13 |
| Metal | 0 | 16 | 34 | 5 | 7 |
| Paper | 9 | 10 | 4 | 56 | 10 |
| Plastic | 4 | 11 | 8 | 6 | 44 |

### KNN confusion matrix

| True label | Cardboard | Glass | Metal | Paper | Plastic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cardboard | 48 | 1 | 1 | 6 | 4 |
| Glass | 20 | 26 | 4 | 10 | 15 |
| Metal | 17 | 6 | 21 | 5 | 13 |
| Paper | 32 | 2 | 5 | 45 | 5 |
| Plastic | 22 | 7 | 10 | 3 | 31 |

Logistic Regression had higher F1 for all five classes. Its most frequent off-diagonal error was metal predicted as glass (16 of 62 metal images). KNN predicted cardboard for 32 of the 89 paper images, contributing to cardboard's high recall (0.8000) and low precision (0.3453). HOG and color histograms capture patterns that can be shared across materials.

## K-Means

K-Means fit five centroids on the training features with random seed 42 and 20 initializations. After fitting, the most frequent true training label in each cluster determined its label. That mapping was frozen before assigning the 359 test images.

| Cluster | Mapped label | Majority votes / training images | Test images |
| ---: | --- | ---: | ---: |
| 0 | Metal | 93 / 258 | 61 |
| 1 | Cardboard | 176 / 393 | 77 |
| 2 | Paper | 142 / 469 | 113 |
| 3 | Paper | 63 / 206 | 38 |
| 4 | Glass | 105 / 347 | 70 |

Mapped test accuracy was **32.31%** and test silhouette was **0.0116**, using the predicted cluster IDs and Euclidean distances between test vectors. The silhouette near zero indicates weak separation. Two clusters mapped to paper, and none had plastic as their majority training label. The supervised models use labels during fitting. K-Means groups images by feature distance and uses labels only to interpret the resulting clusters.

## Saved predictor

The [classifier](../models/trashnet/classifier.joblib) was verified in a new Python process using the held-out original `paper/paper555.jpg`. The reloaded predictor returned `paper`, matching both the true label and the prediction on that image's cached feature vector. The [run guide](README.md) covers inference and regeneration.
