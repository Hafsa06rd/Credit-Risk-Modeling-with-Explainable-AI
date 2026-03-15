#  Credit Risk Modeling with Explainable AI

> A GDPR-compliant, end-to-end machine learning pipeline for credit default prediction :
> built entirely in R, with SHAP-based explainability and a fairness audit.

<br>

[![Language](https://img.shields.io/badge/Language-R-276DC3?style=flat-square&logo=r&logoColor=white)](https://www.r-project.org/)
[![Platform](https://img.shields.io/badge/Platform-Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Framework](https://img.shields.io/badge/Framework-tidymodels-1A162D?style=flat-square)](https://www.tidymodels.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20ML%20Repository-00599C?style=flat-square)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat-square)]()

---

##  Table of Contents

- [Project Overview](#-project-overview)
- [Business Context & Motivation](#-business-context--motivation)
- [Dataset](#-dataset)
- [Project Architecture](#-project-architecture)
- [Key Features](#-key-features)
- [Results & Model Performance](#-results--model-performance)
- [SHAP Explainability](#-shap-explainability)
- [Fairness Audit](#-fairness-audit)
- [Repository Structure](#-repository-structure)
- [How to Run](#-how-to-run)
- [R Libraries Used](#-r-libraries-used)
- [Key Takeaways](#-key-takeaways)

---

##  Project Overview

This project builds a **complete, production-oriented credit risk pipeline** in R, from raw data
to explainable predictions, simulating what a data scientist at a European bank or fintech
would realistically deliver.

The pipeline covers:

- Exploratory Data Analysis (EDA) with business-relevant visualisations
- Full categorical decoding, and domain-specific feature engineering
- Class imbalance handling with **SMOTE**
- Training and tuning of **3 machine learning models**: Logistic Regression, Random Forest, and XGBoost
- Rigorous evaluation using **credit-industry metrics** (ROC-AUC, Precision-Recall, Confusion Matrix)
- **Global and local SHAP explanations** : producing the per-applicant explanations required under EU law
- A **fairness audit** testing for gender and age-based discrimination

>  **Goal:** Demonstrate that a credit scoring system can be both accurate and legally
> compliant, not a trade-off, but a deliberate design requirement.

---

##  Business Context & Motivation

When a bank decides whether to approve a loan, two things must happen:

1. **Predict** whether the borrower is likely to default
2. **Explain** *why* that decision was made

The second point is not optional in Europe. Under **GDPR Article 22** and the **EU AI Act**,
automated decisions that significantly affect individuals (such as loan rejections) must be:

- **Explainable** : the applicant can ask *"Why was I rejected?"* and receive a
  meaningful, feature-level answer
- **Contestable** : the applicant can request a human review of the decision
- **Non-discriminatory** : protected attributes (gender, age) must not unjustifiably
  drive outcomes

A black-box model that outputs "rejected" with no reasoning is legally insufficient in the EU.
This project is designed with that constraint at its core.

---

##  Dataset

**Statlog (German Credit Data)** : sourced directly from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data),
compiled by Prof. Hans Hofmann, University of Hamburg (1994).

| Property | Detail |
|---|---|
| Source | [UCI ML Repository : Dataset #144](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data) |
| Direct file | `german.data` space-separated, no header |
| Direct URL | `https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data` |
| Rows | 1,000 applicants |
| Features | 20 (mix of categorical and numeric) |
| Target | `default` — `good` (1) / `bad` (2) |
| Class balance | ~70% good / 30% bad |
| Missing values | None |
| License | CC BY 4.0 |
| DOI | [10.24432/C5NC77](https://doi.org/10.24432/C5NC77) |

>  **The dataset is loaded automatically in the notebook** via direct URL,
> no manual download or upload is required.

### Feature Descriptions

| # | Feature | Type | Raw Codes | Description |
|---|---|---|---|---|
| 1 | `checking_account` | Categorical | A11–A14 | Status of existing checking account |
| 2 | `duration` | Numeric | — | Loan duration in months |
| 3 | `credit_history` | Categorical | A30–A34 | Credit history status |
| 4 | `purpose` | Categorical | A40–A410 | Purpose of the loan |
| 5 | `credit_amount` | Numeric | — | Loan amount in Deutsche Marks |
| 6 | `savings_account` | Categorical | A61–A65 | Savings account / bonds balance band |
| 7 | `employment` | Categorical | A71–A75 | Employment duration in years |
| 8 | `installment_rate` | Numeric | — | Installment rate as % of disposable income |
| 9 | `personal_status` | Categorical | A91–A95 | Personal status and sex combined |
| 10 | `other_debtors` | Categorical | A101–A103 | Other debtors / guarantors |
| 11 | `residence_since` | Numeric | — | Present residence duration in years |
| 12 | `property` | Categorical | A121–A124 | Property type owned |
| 13 | `age` | Numeric | — | Applicant age in years |
| 14 | `other_installments` | Categorical | A141–A143 | Other installment plans |
| 15 | `housing` | Categorical | A151–A153 | Housing status |
| 16 | `existing_credits` | Numeric | — | Number of existing credits at this bank |
| 17 | `job` | Categorical | A171–A174 | Job skill level |
| 18 | `dependents` | Numeric | — | Number of dependants |
| 19 | `phone` | Categorical | A191–A192 | Telephone registered |
| 20 | `foreign_worker` | Categorical | A201–A202 | Foreign worker status |
| — | `default` *(target)* | Binary | 1 / 2 | `good` = repaid / `bad` = defaulted |

### Note on Encoding
The raw UCI file uses institutional symbolic codes (e.g. `A11`, `A30`, `A91`) for all
categorical variables, and the target is numeric (1 = good, 2 = bad). The notebook includes
a **full decoding step** that translates every code into a human-readable label and recodes
the target before any analysis or modelling takes place.

---

##  Project Architecture

```
UCI Raw Data (.data file, loaded automatically via URL)
                    │
                    ▼
     ┌──────────────────────────┐
     │  Data Loading &          │  ← read.table(), assign 21 column names,
     │  Initial Inspection      │    recode target 1/2 → good/bad factor
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Exploratory Data        │  ← Distribution plots, default rates by
     │  Analysis (EDA)          │    category, violin plots, correlation matrix
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Feature Engineering     │  ← Decode all A** codes into labels,
     │                          │    extract gender from personal_status,
     │                          │    engineer 7 new domain-specific features
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Pre-processing &        │  ← 80/20 stratified split, 5-fold CV,
     │  Splitting               │    SMOTE recipe (training folds only)
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Model Training          │  ← Logistic Regression · Random Forest
     │  & Hyperparameter Tuning │    · XGBoost (tidymodels + Latin hypercube)
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Model Evaluation        │  ← ROC-AUC · Precision-Recall · Confusion
     │                          │    Matrix · Probability distributions
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  SHAP Explainability     │  ← Beeswarm · Bar · Waterfall (×2)
     │                          │    · Dependence plot
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Fairness Audit          │  ← Default & predicted rates by gender
     │                          │    and age group · FPR · Precision · Recall
     └──────────────────────────┘
                    │
                    ▼
     ┌──────────────────────────┐
     │  Risk Segmentation &     │  ← Low / Medium / High tiers validated
     │  Business Recommendations│    against actual default rates
     └──────────────────────────┘
```

---

##  Key Features

###  Rigorous Statistical Methodology
- SMOTE applied **inside the recipe** only on training folds, never on validation
  or test data (a common methodological mistake explicitly avoided here)
- 5-fold stratified cross-validation with Latin hypercube hyperparameter search
- Models evaluated on metrics appropriate for imbalanced credit data not just accuracy

###  Full Categorical Decoding Pipeline
The raw UCI file uses institutional codes (`A11`, `A30`, `A91` …) for all 13 categorical
variables. The notebook includes a complete, documented decoding step before any EDA or
modelling, transforming every code into an interpretable label and making the analysis
fully reproducible and self-explanatory.

### Three-Model Comparison

| Model | Purpose | Engine |
|---|---|---|
| Logistic Regression (LASSO) | Interpretable regulatory baseline | `glmnet` |
| Random Forest | Non-linear relationships; robust to outliers | `ranger` |
| XGBoost | Best raw performance; used for SHAP explanations | `xgboost` |

###  SHAP-Based Explainability
- **Beeswarm plot** : global feature impact with direction and per-applicant distribution
- **Bar chart** : ranked mean absolute SHAP values across all test applicants
- **Waterfall plots** : individual explanation for one high-risk and one low-risk applicant
- **Dependence plot** : how the top feature's effect changes across its range, with interaction effects

###  Fairness Audit
- Actual vs predicted default rates compared across **gender** and **age groups**
- Precision, Recall, and False Positive Rate computed per demographic group
- Findings framed within the context of **GDPR Article 22** and the **EU AI Act**

###  Engineered Features
Seven domain-specific features created on top of the 20 original UCI variables:

| Feature | Formula / Logic | Rationale |
|---|---|---|
| `monthly_payment` | `credit_amount / duration` | Monthly repayment burden |
| `debt_to_income` | `credit_amount / (installment_rate × 100 + 1)` | Standard credit industry metric |
| `high_loan_flag` | 1 if amount > 75th percentile | Binary flag for large loans |
| `long_loan_flag` | 1 if duration > 24 months | Binary flag for long commitments |
| `stable_employment` | 1 if employment ≥ 4 years | Employment stability indicator |
| `young_borrower` | 1 if age < 30 | Higher-risk demographic flag |
| `savings_vs_loan` | Savings band midpoint ÷ credit_amount | Savings adequacy relative to loan size |

---

##  Results & Model Performance

> Results on the **hold-out test set** (20% of data, stratified by target class).

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| **ROC-AUC** | — | — | — |
| **F1 Score** | — | — | — |
| **Precision** | — | — | — |
| **Recall** | — | — | — |
| **Accuracy** | — | — | — |

>  Exact values populate automatically when the notebook is executed.
> XGBoost consistently achieves the highest ROC-AUC across runs.

### Risk Tier Distribution (XGBoost)

Applicants are segmented into three actionable tiers based on predicted default probability:

| Tier | Threshold | Actual Default Rate | Recommended Action |
|---|---|---|---|
| 🟢 Low Risk | < 30% | ~17.8% | Auto-approve |
| 🟡 Medium Risk | 30% – 60% | ~27.8% | Request additional documentation |
| 🔴 High Risk | > 60% | ~63.0% | Mandatory human review (GDPR Art. 22) |

The monotonic increase in actual default rates across tiers (17.8% → 27.8% → 63.0%)
confirms that the model has learned genuinely meaningful patterns, not noise.

---

##  SHAP Explainability

SHAP (SHapley Additive exPlanations) quantifies each feature's contribution to every
individual prediction, making the model explainable at both the global and local level.

### Global View : Which features matter most overall?
The **beeswarm plot** shows all features ranked by mean |SHAP|, with the direction
and distribution of each feature's effect across all test applicants visible simultaneously.

**Top findings from this model:**
- `checking_account_no.account` is the dominant predictor by a wide margin, having no
  checking account is the single strongest signal of default risk
- `credit_history_critical.account` is a strong second signal
- Three of the top six features are **engineered** (`savings_vs_loan`, `monthly_payment`,
  `stable_employment`), confirming that the feature engineering added genuine predictive value

### Local View : Why was *this* applicant flagged?
The **waterfall plot** breaks down a single applicant's prediction into per-feature
contributions, answering exactly what GDPR Article 22 requires a lender to be able to provide:

> *"Your application was flagged primarily because your monthly payment burden is high,
> your loan amount is large relative to your savings, and you have no checking account, 
> together these factors increased your default probability significantly above the average."*

---

## Fairness Audit

The fairness audit tests whether the model treats demographic groups equitably a legal
requirement under the EU AI Act for high-risk AI systems used in financial services.

**Metrics evaluated per group:**
- Actual default rate vs predicted high-risk rate
- Precision and Recall per group
- False Positive Rate (incorrectly flagging creditworthy applicants as risky)

**Key design decisions:**
- `gender` is **extracted** from the `personal_status` column but **excluded from the model**,
  retained only for the post-hoc fairness audit, preventing direct sex-based discrimination
- The audit revealed the model under-flags young applicants (the highest actual risk group)
  and over-flags middle-aged applicants, requiring recalibration before production deployment

---

##  Repository Structure

```
credit-risk-xai/
│
├──  credit_risk_uci_colab.ipynb      ← Main notebook (Google Colab, R kernel)
│
├──  data/
│   └── README.md                       ← Dataset info and citation
│                                         (data loads automatically via URL)
│
├──  outputs/
│   ├── xgb_model.rds                   ← Saved XGBoost model object
│   ├── rf_model.rds                    ← Saved Random Forest model object
│   ├── log_model.rds                   ← Saved Logistic Regression model object
│   ├── test_predictions_with_risk.csv  ← Test set predictions + risk tiers
│   ├── model_metrics.csv               ← All evaluation metrics across models
│   └── shap_importance.csv             ← SHAP feature importance scores
│
└── README.md
```

> **Note on the dataset:** The raw `german.data` file is fetched automatically inside
> the notebook from the UCI repository URL, no local download, upload, or file
> management is needed.

---

##  How to Run

### Prerequisites
- A Google account (for Google Colab), no local R installation required

### Step 1 — Open the Notebook in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Click **File → Upload notebook**
3. Select `credit_risk_uci_colab.ipynb`

### Step 2 — Switch to R Runtime

>  This is the most critical step — the notebook runs **R**, not Python.

1. Click **Runtime → Change runtime type**
2. Set **Runtime type** to **R**
3. Click **Save**

### Step 3 — Run All Cells

Click **Runtime → Run all**.

The dataset downloads automatically from the UCI repository, no manual file
upload or local setup is required.

### Expected Runtime

| Section | Estimated Time |
|---|---|
| System + package installation | ~8–10 min (first run only) |
| Data loading + decoding + EDA | ~1–2 min |
| Feature engineering + recipe | ~1 min |
| Model tuning (all 3 models) | ~10–15 min |
| SHAP + fairness analysis | ~2–3 min |
| **Total** | **~20–30 min** |

>  After the first run, subsequent runs in the same Colab session skip the
> package installation step and complete in approximately 15 minutes.

---

##  R Libraries Used

| Category | Libraries |
|---|---|
| **Data wrangling** | `tidyverse`, `dplyr`, `tidyr`, `stringr` |
| **Visualisation** | `ggplot2`, `patchwork`, `scales`, `ggcorrplot`, `viridis` |
| **Modelling framework** | `tidymodels`, `recipes`, `parsnip`, `workflows`, `tune`, `yardstick`, `rsample`, `dials` |
| **Model engines** | `ranger` (Random Forest), `xgboost` (XGBoost), `glmnet` (Logistic Regression) |
| **Class imbalance** | `themis` (SMOTE) |
| **Explainability** | `shapviz`, `vip` |

---

##  Key Takeaways

This project demonstrates several skills directly relevant to data science and analytics
roles in European industry:

- **End-to-end ML pipeline** built with the modern `tidymodels` ecosystem in R
- **Categorical decoding pipeline** : handling the real UCI format where all
  categorical variables are encoded as institutional symbolic codes
- **Correct SMOTE methodology** : applied within cross-validation folds only,
  explicitly avoiding the data leakage mistake common in portfolio projects
- **Multi-model comparison** with proper hold-out evaluation using credit-specific metrics
- **SHAP explainability** at both global (beeswarm, bar chart) and local (waterfall) level
- **Regulatory awareness** : GDPR Article 22 and EU AI Act compliance embedded in
  pipeline design, not added as an afterthought
- **Fairness auditing** : proactive demographic bias testing framed in EU regulatory context
- **Fully reproducible workflow** : self-contained, runnable on Google Colab with
  automatic data loading, requiring zero local setup

---


##  License
> This project is released for **educational and research purposes**.
 

> The dataset is the **Statlog (German Credit Data)** from the UCI Machine Learning Repository,
compiled by Prof. Hans Hofmann (University of Hamburg, 1994), licensed under **CC BY 4.0**.
Please cite accordingly if you use it in your own work:

```bibtex
@misc{hofmann1994german,
  author    = {Hofmann, Hans},
  title     = {Statlog (German Credit Data)},
  year      = {1994},
  publisher = {UCI Machine Learning Repository},
  doi       = {10.24432/C5NC77},
  url       = {https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data}
}
```
## Note from Me :)
 
> This project was developed as part of an applied portfolio effort in machine learning
and financial data science, combining rigorous evaluation methodology with practical
imbalanced classification techniques. Contributions, suggestions, and feedback are
welcome, feel free to explore!
 
---
 


<p align="center">
  <i>If you found this project useful, consider leaving a star on the repository.</i>
</p>
