# Project 7: Loan Approval Prediction

**Difficulty:** Intermediate &nbsp;|&nbsp; **Model:** Logistic Regression &nbsp;|&nbsp; **Dataset:** [Loan Prediction Dataset — Kaggle (altruistdelhite04)](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)

## Problem Statement

A bank wants to automate a first-pass decision on loan applications by predicting whether a loan will be approved, based on applicant income, credit history, and loan details.

## Business Objective

Build a classification model that predicts loan approval status to speed up initial screening **while keeping the decision process explainable** — the bank needs a model whose reasoning a loan officer can inspect and trust, not just a black-box prediction.

## Repository Structure

```
AIML-Project-RollNo-XXXXX/
├── Dataset/
│   ├── loan_train_raw.csv       # original data, as downloaded
│   └── loan_train_cleaned.csv   # after imputation (Section 2)
├── Notebook/
│   └── Loan_Approval_Prediction.ipynb   # full, executed analysis
├── Images/
│   └── 01–08_*.png              # EDA, confusion matrix, coefficient charts
├── App/
│   └── (Streamlit deployment — see Section 8 and App/README.md)
└── README.md
```

> **Note:** rename `RollNo-XXXXX` in the folder name to your actual roll number before submitting.

## Dataset

- **Source:** Kaggle, [`altruistdelhite04/loan-prediction-problem-dataset`](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset)
- **Size:** 614 rows × 13 columns
- **Target:** `Loan_Status` (`Y` = Approved, `N` = Rejected)
- **Features:** `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`

## Workflow

`Data Collection → Data Cleaning → EDA → Feature Engineering → Model Building → Evaluation → Factor Analysis`

## 1. Data Cleaning

This dataset has missing values spread across seven columns, so rows were **imputed, not dropped**, to avoid losing a large share of a relatively small (614-row) dataset:

| Column(s) | Missing | Strategy |
|---|---|---|
| `Gender`, `Married`, `Self_Employed` | 13 / 3 / 32 | Mode |
| `Dependents` | 15 | Mode, then `'3+' → 3`, cast to int |
| `LoanAmount`, `Loan_Amount_Term` | 22 / 14 | Median |
| `Credit_History` | 50 | Kept a `Credit_History_Missing` flag, then mode-imputed (see Factor Analysis — missingness itself turned out to matter) |
| `Loan_ID` | — | Dropped (identifier, no predictive value) |

## 2. Exploratory Data Analysis

**Approval rate by Credit History** — the single strongest split in the dataset:

![Approval rate by credit history](Images/01_approval_rate_by_credit_history.png)

Applicants with a qualifying credit history are approved **~79%** of the time; applicants without one are approved only **~8%** of the time.

**Income and loan amount, by outcome** — approved and rejected applicants have almost identical income and loan-size distributions; on their own, these fields barely separate the two classes:

![Applicant income distribution](Images/02_applicant_income_distribution.png)
![Loan amount distribution](Images/03_loan_amount_distribution.png)

**Approval rate by Property Area and Education** — Semiurban applicants have the highest approval rate (~77%) vs. Urban (~66%) and Rural (~61%); Graduates are approved somewhat more often than non-graduates (~71% vs ~61%):

![Approval rate by property area](Images/04_approval_rate_by_property_area.png)
![Approval rate by education](Images/05_approval_rate_by_education.png)

**Correlation heatmap** — confirms the pattern numerically: `Credit_History` correlates with `Loan_Status` at **0.54**, while every other numeric field sits close to 0:

![Correlation heatmap](Images/06_correlation_heatmap.png)

## 3. Feature Engineering

- `total_income` = `ApplicantIncome` + `CoapplicantIncome`
- `loan_income_ratio` = `LoanAmount` / `total_income`
- One-hot encoded `Gender`, `Married`, `Education`, `Self_Employed`, `Property_Area` (`drop_first=True`)
- `Dependents` converted to a clean numeric feature during cleaning

**Note:** `ApplicantIncome` and `CoapplicantIncome` are excluded from the *model* matrix (though used above in EDA) because `total_income` is their exact sum — keeping all three would create perfect multicollinearity and destabilize the coefficients the factor analysis depends on.

## 4. Model Building

- 80/20 train/test split, **stratified** on `Loan_Status`
- Continuous features standardized (fit on train only, to avoid leakage) so coefficients are comparable to each other
- **Logistic Regression** (`scikit-learn`, `max_iter=1000`)

## 5. Results

| Metric | Score |
|---|---|
| Accuracy | **85.4%** |
| Precision (Approved) | **83.2%** |
| Recall (Approved) | **98.8%** |
| F1 Score | **90.3%** |

![Confusion matrix](Images/07_confusion_matrix.png)

The model is excellent at catching genuine approvals (99% recall) but misses roughly 45% of true rejections — a direct consequence of `Credit_History` dominating the decision and the training data itself skewing ~69% approved. In practice, this model works best as a **fast first-pass filter**, with predicted approvals for applicants who lack a credit history still routed to a human reviewer.

## 6. Factor Analysis — What Drives Approval vs Rejection *(Additional Requirement)*

Because every feature was standardized consistently, logistic regression coefficients are directly comparable. A positive coefficient pushes toward **approval**; negative pushes toward **rejection**. Odds ratio = how much the odds of approval multiply per one-unit (one std. dev., for continuous features) increase.

![Feature coefficients](Images/08_feature_coefficients.png)

**Top factors driving approval:**
1. **`Credit_History`** — by far the dominant factor. A qualifying credit history multiplies the odds of approval by **~23x**. Nothing else comes close.
2. **`Property_Area_Semiurban`** — meaningfully better odds than the rural baseline.
3. **`Married_Yes`** — married applicants see somewhat better odds.
4. **`Property_Area_Urban`** — a smaller positive lift over rural.
5. **`Dependents`** — a small positive effect.

**Top factors driving rejection:**
1. **`Credit_History_Missing`** — applicants whose credit history wasn't on file skew toward rejection, even after imputing a value for the model. The *absence* of the data is itself a signal.
2. **`Education_Not Graduate`** — non-graduates have lower odds of approval than graduates.
3. **`Self_Employed_Yes`** — a modest negative effect, plausibly reflecting less predictable/verifiable income.
4. **`total_income`** — surprisingly, a small *negative* association once `loan_income_ratio` is already in the model — consistent with the near-zero raw correlation seen in the heatmap. Raw income alone barely moves this decision; it's the loan's size *relative to* income, and credit history, that matter far more.
5. **`Gender_Male`** — a small negative effect relative to the baseline in this dataset.

**Bottom line:** this dataset tells a clear, single-factor-dominant story. `Credit_History` overshadows income, loan amount, and demographics combined; property area, marital status, and education provide second-order adjustments; and missing credit data / non-graduate education / self-employment nudge toward rejection. That concentration of signal is exactly what makes the model explainable, in line with the business objective.

## 7. Conclusion & Recommendation

- Logistic Regression reaches **~85% accuracy** with strong recall on approvals, on cleaned and engineered features.
- **`Credit_History` is the dominant driver of loan approval** (odds ratio ≈ 23x), confirming both the raw correlation and the group approval-rate analysis.
- Recommend using the model as a **first-pass triage tool**: auto-approve high-confidence cases, and route borderline predictions — especially applicants with missing credit history — to a human underwriter.

## 8. Deployment (Streamlit)

The model is deployed as an interactive **Loan Eligibility Assistant** in `App/` — fill in an
application's details and get a live prediction plus a personalized, per-applicant breakdown of which
factors pushed it toward approval or rejection.

```bash
cd App
pip install -r requirements.txt
streamlit run app.py
```

To put it online for free, see **[`App/README.md`](App/README.md)** — the short version is: push this
repo to GitHub, connect it at [share.streamlit.io](https://share.streamlit.io), and set the main file
path to `App/app.py`.

## How to Reproduce

```bash
pip install -r requirements.txt
jupyter notebook Notebook/Loan_Approval_Prediction.ipynb
```

## Author

- **Name:** _[Your Name]_
- **Roll No:** _[XXXXX]_
