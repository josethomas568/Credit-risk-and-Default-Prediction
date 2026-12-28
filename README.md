# Credit card default prediction

Which credit card customers will miss their next payment? This project compares three models on 30,000 accounts and explains what drives the predictions.

**Result:** XGBoost is the best of the three, with an AUC of 0.778 on 6,000 held-out accounts.

| Model | AUC | KS | Gini |
|---|---|---|---|
| Logistic regression | 0.743 | 0.383 | 0.485 |
| Decision tree | 0.766 | 0.419 | 0.532 |
| **XGBoost** | **0.778** | **0.426** | **0.555** |

![ROC curves for the three models](figures/roc_curve.png)

## What drives the predictions

The number of missed payments is the strongest signal, then the latest payment status and the share of the credit limit in use.

![SHAP summary for the XGBoost model](figures/shap_summary.png)

## How it works

- **Data:** [UCI Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset). 30,000 accounts, of which 22.1% default.
- **Split:** 80% training and 20% test, with the same default rate in each.
- **New features:** average utilization, total billed, total paid, payment ratio, missed payments and payment trend.
- **Class imbalance:** all three models give more weight to defaults.
- **Segments:** K-means finds one large group of 11,086 accounts with a 33% default rate. The two other large groups are at 16% and 17%.

## Limits

- Because defaults get more weight, the scores rank customers but are not true default probabilities.
- There is one train/test split and no confidence intervals.
- The data is from 2005, so it says little about customers today.
- The inputs include sex, marital status and age. A real lender would have to remove or justify them.

## Run it

Open `Credit Risk and Default Prediction Engine.ipynb` in Jupyter.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap kagglehub jupyter
```

The notebook reads the CSV from a local path. Change that path to your copy of `UCI_Credit_Card.csv`.

## Related project

[credit-risk-data-mart](https://github.com/josethomas568/credit-risk-data-mart) uses the same data to track how accounts move toward default month by month.
