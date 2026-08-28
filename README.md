# Telco Customer Churn Prediction

Predicting customer churn for a telecom provider using the IBM Telco Customer Churn dataset with an emphasis on avoiding data leakage and building an interpretable baseline before adding complexity.

**Status: Version 1 (baseline)** — this is a work in progress. See [Roadmap](#roadmap) for what's planned next.

## Project overview

Customer churn is when a subscriber leaves for a competitor and is one of the most direct costs a telecom company faces. This project builds a data pipeline and baseline model to predict which customers are at risk of churning using account, service and billing information.

The focus of v1 is less "best possible AUC" and more about getting the fundamentals right like catching leakage, handling categorical encoding correctly and building a clean, reproducible pipeline that later versions can extend without needing a rewrite.

## Dataset

[IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) — 7,043 customers, 33 original columns, covering demographics, account details (contract type, tenure, payment method), subscribed services, and churn outcome.

## Key decisions and why

**Leakage removal.** The raw dataset includes `Churn Score`, `Churn Reason`, and `CLTV` which are all derived from or dependent on the churn outcome itself. `Churn Score` in particular is IBM's own pre-computed churn propensity score; including it would mean the model just learns to reproduce another model's output rather than predicting from real, pre-outcome customer data. All three were dropped before any feature engineering.

**Duplicate target handling.** The dataset contains both `Churn Value` (0/1) and `Churn Label` ("Yes"/"No") — the same information twice. `Churn Value` was kept as the target; `Churn Label` was dropped so it couldn't accidentally be encoded as a feature.

**Careful categorical encoding.** Several columns (`Multiple Lines`, `Online Security`, `Tech Support`, etc.) look binary but actually carry a third value (`"No internet service"` / `"No phone service"`). Mapping these directly to 0/1 would have silently converted hundreds of rows to `NaN`. These were one-hot encoded instead of binary-mapped and the resulting redundant dummy column (`Multiple Lines_No phone service`, which duplicates `Phone Service`) was dropped explicitly.

**Customer ID preserved, not just dropped.** `CustomerID` is excluded from the model's features (it's a unique identifier with no predictive value) but retained separately so predictions can still be mapped back to individual customers for business reporting.

**Train/test split before scaling.** Numeric features are scaled using a `StandardScaler` fit only on the training set, then applied to the test set thus avoiding leakage of test-set statistics into training.

## Pipeline

```
datapreparation()   → loads raw data, removes leakage/dead columns, fixes dtype issues
encode_features()   → maps true binary columns, one-hot encodes multi-category columns
build_baseline_model() → splits, scales, trains a baseline model, reports metrics + ROC curve
```

Each stage is a separate function, so intermediate output can be inspected before moving to the next step and deliberately not one monolithic function.

## Current results (v1 baseline: Logistic Regression)

<img width="329" height="152" alt="image" src="https://github.com/user-attachments/assets/5fe4ee16-9c46-45c0-be42-5e49947205a2" />


<img width="536" height="546" alt="image" src="https://github.com/user-attachments/assets/5509e75e-846c-473a-a566-6c3be26d9abf" />


## Roadmap

- [ ] Compare logistic regression against a tree-based model (Random Forest / XGBoost)
- [ ] Address class imbalance directly (currently ~73.5% / 26.5%) via `class_weight` or resampling
- [ ] Formal feature selection / importance analysis
- [ ] Translate model output into a business-facing recommendation (e.g. risk-tier segmentation for retention targeting)
- [ ] Add a precision-recall curve alongside ROC, given the class imbalance

## Tech stack

Python, pandas, scikit-learn, matplotlib

## Repository structure

```
├── TelcomChurnPrediction.ipynb   # main notebook
├── README.md
└── data/                        
```
