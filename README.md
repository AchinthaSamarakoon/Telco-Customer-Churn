# Telco Customer Churn Prediction (CM2604 Machine Learning)

Binary classification to predict whether a telecom customer will churn, using
K-Nearest Neighbours, Logistic Regression and Random Forest (scikit-learn).

## Dataset
Telco Customer Churn (Kaggle): https://www.kaggle.com/datasets/blastchar/telco-customer-churn
7,043 customers, 21 columns, about 26.5% churn.

## Project structure
- data/ : the dataset (WA_Fn-UseC_-Telco-Customer-Churn.csv)
- notebooks/churn_analysis.ipynb : full analysis (EDA, preprocessing, modelling, tuning, evaluation)
- figures/ : plots saved by the notebook
- requirements.txt : Python packages needed

## What the notebook does
1. Exploratory data analysis and data quality checks
2. Preprocessing: cleaning, feature engineering (NumAddOns), one-hot encoding, scaling, stratified 80/20 split
3. Baseline (default) and tuned models, using 5-fold cross-validation on the training set
4. Evaluation on the test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves
5. Feature importance (Random Forest) and coefficients (Logistic Regression)

## Results (tuned models, test set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN | 0.779 | 0.582 | 0.586 | 0.584 | 0.830 |
| Logistic Regression | 0.746 | 0.514 | 0.802 | 0.626 | 0.835 |
| Random Forest | 0.766 | 0.542 | 0.765 | 0.634 | 0.843 |

## How to run
1. Create and activate a virtual environment (optional)
2. Install the packages: pip install -r requirements.txt
3. Open notebooks/churn_analysis.ipynb and choose Run All