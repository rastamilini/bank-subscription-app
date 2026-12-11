"""Shared logic for the Streamlit app: the same inputs, cleaning rules and scoring as the project file
(Bank_Term_Deposit_Project.ipynb, 70:15:15 training/validation/test design)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # repository root
CATEGORICAL = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'day_of_week', 'poutcome']
NUMERIC = ['age', 'campaign', 'pdays', 'previous', 'prev_contacted',
           'emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
ECON = ['emp.var.rate', 'cons.price.idx', 'cons.conf.idx', 'euribor3m', 'nr.employed']
INPUTS = CATEGORICAL + NUMERIC
NAMES = {'LR': 'Logistic regression', 'SVM': 'SVM (RBF)', 'RF': 'Random forest'}

LABELS = {
    'age': 'Age (years)', 'job': 'Job', 'marital': 'Marital status', 'education': 'Education',
    'default': 'Credit in default?', 'housing': 'Housing loan?', 'loan': 'Personal loan?',
    'contact': 'Contact channel', 'month': 'Month of contact', 'day_of_week': 'Day of week',
    'campaign': 'Contacts in this campaign (including this one)', 'previous': 'Contacts in previous campaigns',
    'poutcome': 'Outcome of previous campaign', 'pdays': 'Days since last contact in a previous campaign',
    'emp.var.rate': 'Employment variation rate', 'cons.price.idx': 'Consumer price index',
    'cons.conf.idx': 'Consumer confidence index', 'euribor3m': '3-month Euribor rate (%)',
    'nr.employed': 'Number of employees (thousands)', 'prev_contacted': 'Contacted in a previous campaign',
}


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the project's cleaning rules to raw client rows (UCI column names).
    Drops call duration, adds prev_contacted and recodes pdays = 999 to -1. 'unknown' stays a category."""
    out = frame.copy()
    out.columns = [c.strip().strip('"') for c in out.columns]
    if 'prev_contacted' not in out.columns:
        out['pdays'] = pd.to_numeric(out['pdays'])
        out['prev_contacted'] = (out['pdays'] != 999).astype(int)
        out.loc[out['pdays'] == 999, 'pdays'] = -1
    missing = [c for c in INPUTS if c not in out.columns]
    if missing:
        raise ValueError('Missing columns: ' + ', '.join(missing))
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c])
    for c in CATEGORICAL:
        out[c] = out[c].astype(str).str.strip().str.strip('"')
    return out


def load():
    """Load the three selected pipelines, their settings and the training reference data."""
    meta = json.load(open(ROOT / 'models' / 'selected_settings.json'))
    models = {a: joblib.load(ROOT / 'models' / f"{a}_{v['treatment']}.joblib") for a, v in meta.items()}
    ref = pd.read_csv(ROOT / 'data' / 'train_reference.csv')
    return meta, models, ref


def scores(model, X: pd.DataFrame) -> np.ndarray:
    """Probability for LR, class-weighted score for RF, decision value for the SVM."""
    clf = model.named_steps['clf']
    return model.decision_function(X[INPUTS]) if hasattr(clf, 'support_vectors_') else model.predict_proba(X[INPUTS])[:, 1]


def top_percent(score: float, ref_scores: np.ndarray) -> float:
    """Share of past (training) clients scoring at or above this client: 'top x%'."""
    return max(1.0, 100.0 * (1 - np.searchsorted(ref_scores, score) / len(ref_scores)))
