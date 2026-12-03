"""Shared settings and helpers for the bank term-deposit subscription project.

Every notebook imports from this module, so the cleaning rules, feature lists
and preprocessing pipeline are defined once and applied identically everywhere.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------- settings
SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "bank-additional-full.csv"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "y"
LEAKY = ["duration"]  # known only after the call ends (Moro et al., 2014b)

CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign", "pdays", "previous", "prev_contacted",
           "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]


def load_raw() -> pd.DataFrame:
    """Read the UCI bank-additional-full file (41,188 rows, ordered by date)."""
    df = pd.read_csv(RAW)
    df.insert(0, "order", np.arange(len(df)))  # keep the original date order
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the documented cleaning and feature-engineering rules.

    1. Remove exact duplicate records (ignoring the order column).
    2. Drop the leaky `duration` attribute.
    3. Recode pdays: 999 means 'never contacted before'. Add a binary
       prev_contacted flag and set pdays to -1 for clients never contacted,
       so the placeholder is not read as '999 days'.
    4. Encode the target as 1 (subscribed) / 0 (not subscribed).
    'unknown' codes are kept as their own category.
    """
    out = df.loc[~df.drop(columns="order").duplicated()].copy()
    out = out.drop(columns=LEAKY)
    out["prev_contacted"] = (out["pdays"] != 999).astype(int)
    out.loc[out["pdays"] == 999, "pdays"] = -1
    out[TARGET] = (out[TARGET] == "yes").astype(int)
    return out.reset_index(drop=True)


def make_preprocessor(scale: bool = True) -> ColumnTransformer:
    """One-hot encode categoricals; standardise numerics (needed for LR and SVM)."""
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
         ("num", num, NUMERIC)],
        verbose_feature_names_out=False,
    )


def features_target(df: pd.DataFrame):
    return df[CATEGORICAL + NUMERIC], df[TARGET]
