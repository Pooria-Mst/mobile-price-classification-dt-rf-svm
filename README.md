# Mobile Price Range Classification (Decision Tree, Random Forest, SVM)

Predicting a phone's price range (0 = low, 1 = medium, 2 = high, 3 = very high) from its specifications, and comparing three classifiers.

Kaggle notebook (with all outputs): https://www.kaggle.com/code/pooriamst/mobile-price-classification-dt-rf-svm

Dataset: https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification

## Data

2,000 labelled phones with 20 features (battery, RAM, camera megapixels, screen size and resolution, 3G/4G, Wi-Fi and so on), plus 1,000 unlabelled phones for prediction. The four price ranges are balanced.

## Approach

1. Data checks, distributions, correlations and skewness. RAM is by far the strongest signal (correlation 0.92 with price range), followed by battery power and screen resolution.
2. Removed physically implausible rows: pixel height of 0 and screen width of 1.5 cm or less. 1,609 phones remain.
3. Features scaled with MinMaxScaler.
4. Stratified 80/20 train/test split (322 test phones). Each model tuned with 5-fold `GridSearchCV` on the training set only.
5. Final predictions for the unlabelled phones by majority vote of the three models, using the scaler fitted on the training data.

## Results (test set, 322 phones)

| Model | Best parameters | Accuracy | Macro F1 |
|---|---|---|---|
| Decision Tree | entropy, max_depth 8 | 0.845 | 0.84 |
| Random Forest | log_loss, max_depth 8, 100 trees | 0.882 | 0.88 |
| **SVM** | **linear kernel, C = 1000** | **0.953** | **0.95** |

A linear SVM beats both tree models by a clear margin, which fits the data: price range rises almost linearly with RAM. Most SVM errors are between neighbouring classes (for example medium predicted as low), never two classes apart.

## What I fixed in this version

- Confusion matrices and classification reports were computed on the whole dataset, which includes training data; they now use the test set only.
- The unlabelled phones were scaled with a new scaler fitted on them; they now use the scaler fitted on the training data.
- Two prediction variables were swapped (Decision Tree and SVM); now each holds its own model's predictions.

## Limitations

- Removing phones with a screen width of 1.5 cm or less drops about 20% of the data. Most of those rows are probably recording errors, but it is a strong filter.
- The Random Forest has no fixed random seed, so its score can move by about a point between runs.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, seaborn, Plotly
