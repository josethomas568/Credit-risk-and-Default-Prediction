# Credit Risk and Default Prediction

Predicts whether a credit card client will default next month, using the UCI *Default of Credit Card Clients* dataset (30,000 clients, 22.1% default rate). The notebook covers data exploration, feature engineering, three models, risk segments and SHAP explanations.

## Results

Scored on a stratified 20% hold-out set (6,000 clients).

| Model | AUC | KS | Gini |
| :--- | :--- | :--- | :--- |
| Logistic Regression | 0.743 | 0.383 | 0.485 |
| Decision Tree (depth 6) | 0.766 | 0.419 | 0.532 |
| **XGBoost** | **0.778** | **0.426** | **0.555** |

XGBoost results can move by about 0.002 AUC between library versions.

## Method

- **Features:** the original fields plus average utilization, total billed, total paid, payment ratio, number of late months, and payment trend.
- **Class imbalance:** balanced class weights, and `scale_pos_weight` for XGBoost.
- **Segments:** K-means with four clusters on utilization, late payments, payment ratio, limit and total bill. The default rate in the highest-risk cluster is 33%.
- **Explanation:** SHAP summary plot for the XGBoost model.

## Limits

- Class weighting shifts the predicted probabilities up. Use the scores to rank clients, not as default probabilities, unless you calibrate them.
- The models use sex, age, education and marital status. A real lending model would need a fairness and legal review of these fields.
- The data covers clients in Taiwan in 2005.

## Run

```bash
pip install -r requirements.txt
jupyter notebook "Credit Risk and Default Prediction Engine.ipynb"
```

The notebook downloads the data with `kagglehub`.

## Related project

[credit-risk-data-mart](https://github.com/josethomas568/credit-risk-data-mart) builds a SQL risk data mart and dashboard on the same dataset.

Developed by Jose Thomas
