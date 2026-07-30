"""
Shared data + model pipeline for the Loan Eligibility Assistant.

This mirrors the cleaning / feature engineering / training steps from the project
notebook exactly, so predictions made by the app are consistent with the analysis
in Notebook/Loan_Approval_Prediction.ipynb. The model is trained fresh at app
startup (and cached) rather than unpickled, so there's no risk of a scikit-learn
version mismatch between this environment and wherever the app is deployed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                              precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

APP_DIR = Path(__file__).resolve().parent
DATA_PATH = APP_DIR / "data" / "loan_train_raw.csv"

CONTINUOUS_COLS = ["total_income", "loan_income_ratio", "LoanAmount", "Loan_Amount_Term", "Dependents"]


def load_and_clean(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)

    for col in ["Gender", "Married", "Self_Employed"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
    df["Dependents"] = df["Dependents"].replace("3+", "3").astype(int)

    for col in ["LoanAmount", "Loan_Amount_Term"]:
        df[col] = df[col].fillna(df[col].median())

    df["Credit_History_Missing"] = df["Credit_History"].isnull().astype(int)
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0]).astype(int)

    df = df.drop(columns=["Loan_ID"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_income"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    df["loan_income_ratio"] = df["LoanAmount"] / df["total_income"]

    df_model = pd.get_dummies(
        df,
        columns=["Gender", "Married", "Education", "Self_Employed", "Property_Area"],
        drop_first=True,
    )
    df_model = df_model.drop(columns=["ApplicantIncome", "CoapplicantIncome"])

    if "Loan_Status" in df_model.columns:
        df_model["Loan_Status"] = (df_model["Loan_Status"] == "Y").astype(int)

    return df_model


def train() -> dict:
    """Runs the full pipeline once and returns everything the app needs."""
    raw = load_and_clean()
    df_model = engineer_features(raw)

    X = df_model.drop(columns=["Loan_Status"])
    y = df_model["Loan_Status"]
    feature_columns = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[CONTINUOUS_COLS] = scaler.fit_transform(X_train[CONTINUOUS_COLS])
    X_test_scaled[CONTINUOUS_COLS] = scaler.transform(X_test[CONTINUOUS_COLS])
    X_train_scaled = X_train_scaled.astype(float)
    X_test_scaled = X_test_scaled.astype(float)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    coef_df = pd.DataFrame({"feature": feature_columns, "coefficient": model.coef_[0]})
    coef_df["odds_ratio"] = np.exp(coef_df["coefficient"])
    coef_df = coef_df.sort_values("coefficient", ascending=False).reset_index(drop=True)

    # Training-set mean of every feature, in the same (scaled) representation used for
    # modeling. Continuous columns are ~0 here by construction of StandardScaler; binary/
    # one-hot columns are the training proportion of 1s (e.g. ~0.85 for Credit_History).
    # Used as the baseline for per-applicant contribution breakdowns below.
    feature_means = X_train_scaled.mean()

    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "continuous_cols": CONTINUOUS_COLS,
        "metrics": metrics,
        "coef_df": coef_df,
        "raw_df": raw,
        "feature_means": feature_means,
    }


def build_input_row(form: dict, feature_columns: list) -> pd.DataFrame:
    """Turns a dict of raw form values into a single-row frame matching feature_columns."""
    total_income = form["ApplicantIncome"] + form["CoapplicantIncome"]
    loan_income_ratio = form["LoanAmount"] / total_income if total_income > 0 else 0.0

    row = {col: 0 for col in feature_columns}
    row["Dependents"] = form["Dependents"]
    row["LoanAmount"] = form["LoanAmount"]
    row["Loan_Amount_Term"] = form["Loan_Amount_Term"]
    row["Credit_History"] = form["Credit_History"]
    row["Credit_History_Missing"] = form["Credit_History_Missing"]
    row["total_income"] = total_income
    row["loan_income_ratio"] = loan_income_ratio

    if form["Gender"] == "Male" and "Gender_Male" in row:
        row["Gender_Male"] = 1
    if form["Married"] == "Yes" and "Married_Yes" in row:
        row["Married_Yes"] = 1
    if form["Education"] == "Not Graduate" and "Education_Not Graduate" in row:
        row["Education_Not Graduate"] = 1
    if form["Self_Employed"] == "Yes" and "Self_Employed_Yes" in row:
        row["Self_Employed_Yes"] = 1
    area_col = f"Property_Area_{form['Property_Area']}"
    if area_col in row:
        row[area_col] = 1

    return pd.DataFrame([row])[feature_columns]


def predict_one(bundle: dict, form: dict):
    row = build_input_row(form, bundle["feature_columns"])
    row_scaled = row.copy().astype(float)
    row_scaled[bundle["continuous_cols"]] = bundle["scaler"].transform(row[bundle["continuous_cols"]])

    model = bundle["model"]
    proba_approved = model.predict_proba(row_scaled)[0, 1]
    prediction = int(proba_approved >= 0.5)

    # Contribution relative to a "typical" (training-average) applicant, not relative to
    # zero -- otherwise an applicant with Credit_History=0 would show a contribution of
    # exactly 0 for that field (rather than a strong negative one), which understates the
    # very thing that usually explains the prediction.
    deviation = row_scaled.iloc[0] - bundle["feature_means"]
    contributions = pd.DataFrame({
        "feature": bundle["feature_columns"],
        "contribution": model.coef_[0] * deviation.values,
    }).sort_values("contribution", ascending=False)

    return {
        "prediction": prediction,
        "proba_approved": float(proba_approved),
        "contributions": contributions,
    }
