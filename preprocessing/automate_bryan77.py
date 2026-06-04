"""automate_bryan77.py

Automated preprocessing for the Telco Customer Churn dataset.

This file is the *automation* version of the manual steps explored in
`Eksperimen_bryan77.ipynb`. The steps are identical; only the structure
differs (the notebook does everything inline, here it is wrapped into
reusable, testable functions).

Pipeline
--------
1. load_data        : read the raw CSV
2. clean_data       : drop the `customerID`, coerce `TotalCharges` to numeric,
                      impute missing `TotalCharges` with the median
3. encode_features  : map the target + binary columns to 0/1 and one-hot encode
                      the remaining multi-category columns
4. preprocess_data  : orchestrates 1-3, optionally saves a single clean CSV and
                      returns a stratified train/test split ready for training

Note on scaling
---------------
Feature scaling (StandardScaler) is intentionally NOT baked into the saved CSV.
It is applied later *inside the model Pipeline* (Kriteria 2) so the scaler is
fitted only on the training fold (no data leakage) and travels with the model
when it is served (Kriteria 4).

CLI
---
    python automate_bryan77.py \
        --input ../telco_raw/Telco-Customer-Churn.csv \
        --output telco_preprocessing/telco_churn_preprocessed.csv

Import
------
    from automate_bryan77 import preprocess_data
    X_train, X_test, y_train, y_test = preprocess_data(
        "../telco_raw/Telco-Customer-Churn.csv")
"""
from __future__ import annotations

import argparse
import os
from typing import Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# --- Column configuration -------------------------------------------------- #
TARGET = "Churn"
ID_COL = "customerID"
BINARY_YES_NO = ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
RANDOM_STATE = 42


def load_data(path: str) -> pd.DataFrame:
    """Read the raw Telco Customer Churn CSV into a DataFrame."""
    df = pd.read_csv(path)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the identifier column and fix the `TotalCharges` column.

    `TotalCharges` is stored as text and contains a handful of blank strings
    (customers with tenure == 0). They are coerced to NaN then imputed with the
    column median.
    """
    df = df.copy()

    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    median_total = df["TotalCharges"].median()
    df["TotalCharges"] = df["TotalCharges"].fillna(median_total)

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode the target, the binary columns and one-hot the rest."""
    df = df.copy()

    # Target: Yes/No -> 1/0
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0}).astype(int)

    # gender: Female/Male -> 0/1
    df["gender"] = df["gender"].map({"Female": 0, "Male": 1}).astype(int)

    # Binary Yes/No columns -> 1/0
    for col in BINARY_YES_NO:
        df[col] = df[col].map({"Yes": 1, "No": 0}).astype(int)

    # Remaining categorical (object) columns -> one-hot (drop_first to avoid
    # the dummy-variable trap / perfect collinearity).
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # get_dummies produces bool columns -> cast to int for a fully numeric CSV.
    bool_cols = df.select_dtypes(include="bool").columns
    if len(bool_cols) > 0:
        df[bool_cols] = df[bool_cols].astype(int)

    # Keep the target as the last column for convenience.
    ordered = [c for c in df.columns if c != TARGET] + [TARGET]
    return df[ordered]


def preprocess_data(
    input_path: str,
    output_path: Union[str, None] = None,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    return_split: bool = True,
):
    """Run the full preprocessing pipeline.

    Parameters
    ----------
    input_path : str
        Path to the raw CSV.
    output_path : str, optional
        If given, the cleaned + encoded dataset is written here as a single CSV.
    test_size, random_state : split configuration.
    return_split : bool
        If True (default) returns (X_train, X_test, y_train, y_test).
        If False returns the full cleaned DataFrame.
    """
    df = load_data(input_path)
    df = clean_data(df)
    df = encode_features(df)

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        df.to_csv(output_path, index=False)

    if not return_split:
        return df

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated preprocessing for the Telco Customer Churn dataset."
    )
    parser.add_argument(
        "--input",
        default="../telco_raw/Telco-Customer-Churn.csv",
        help="Path to the raw CSV file.",
    )
    parser.add_argument(
        "--output",
        default="telco_preprocessing/telco_churn_preprocessed.csv",
        help="Where to write the preprocessed CSV.",
    )
    args = parser.parse_args()

    df = preprocess_data(args.input, args.output, return_split=False)
    churn_rate = df[TARGET].mean()
    print("=" * 60)
    print("Preprocessing complete.")
    print(f"  Input      : {args.input}")
    print(f"  Output     : {args.output}")
    print(f"  Shape      : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"  Features   : {df.shape[1] - 1}")
    print(f"  Churn rate : {churn_rate:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
