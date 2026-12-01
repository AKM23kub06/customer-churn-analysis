# Customer Churn Analysis & Prediction

Exploratory analysis and churn prediction model for a telecom company: **why customers leave, and who is likely to leave next.**

![Churn by key features](images/churn_by_key_features.png)

## Problem
26.5% of customers in the dataset churned. Keeping an existing customer is cheaper than winning a new one, so the business needs to know **what drives churn** and **which customers to contact first**.

## Data
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d): 7,043 customers, 20 features:
- demographics (gender, senior citizen, partner, dependents)
- services (phone, internet type, security, tech support, streaming)
- account (tenure, contract, payment method, monthly and total charges)

## Approach
1. **Cleaning.** Fixed `TotalCharges` stored as text; its 11 missing values belong to brand-new customers and are set to 0.
2. **EDA.** Churn rate by every feature, tenure cohorts, contract × internet heatmap.
3. **Preprocessing.** `ColumnTransformer` (scaling + one-hot) inside a `Pipeline`, so nothing leaks from the test data.
4. **Modeling.** Logistic Regression, Random Forest and Gradient Boosting compared with stratified 5-fold CV; class imbalance handled with `class_weight="balanced"`.
5. **Evaluation.** Held-out test set, ROC curves, confusion matrix, and **threshold tuning** framed as a business trade-off.
6. **Interpretation.** Permutation importance plus logistic regression coefficients.

## Results

| Model | CV ROC-AUC | Recall (churn) | Precision (churn) |
|---|---|---|---|
| **Logistic Regression** | **0.846** | 0.80 | 0.52 |
| Random Forest | 0.845 | 0.77 | 0.54 |
| Gradient Boosting | 0.843 | 0.78 | 0.53 |

**Test ROC-AUC: 0.841.** The simple, interpretable logistic regression performs as well as the ensembles, so it was chosen as the final model. At the 0.4 threshold it catches **87% of churners**.

![Evaluation](images/evaluation.png)

## Key insights
- **53%** of customers churn in their first 6 months, compared with **10%** after 4 years.
- **Month-to-month** contracts: 43% churn; **two-year** contracts: 3%.
- **Fiber optic** customers churn at 42%, 2× more often than DSL customers, which may point to a price or quality issue.
- **Electronic check** payers and customers **without tech support** churn 2–3× more.

## Recommendations
- Onboarding program for the first 6 months
- Discounts for moving from month-to-month to longer contracts, starting with fiber customers
- Audit the fiber product (pricing, outages)
- Promote automatic payments; bundle tech support into fiber plans
- A monthly risk list from the model for the retention team

## How to run
```bash
git clone <repo-url>
cd customer-churn-analysis
pip install -r requirements.txt
jupyter notebook churn_analysis.ipynb
```

## Tech stack
Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Jupyter

## Project structure
```
├── churn_analysis.ipynb   # full analysis and modeling
├── data/telco_churn.csv   # dataset
├── images/                # saved charts
├── requirements.txt
└── README.md
```
