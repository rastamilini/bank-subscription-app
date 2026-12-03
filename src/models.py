"""Model pipelines shared by notebooks 03-05 and the Streamlit app.

`build` reproduces exactly the pipelines tuned in notebook 03:
[SMOTE-NC] -> preprocessing (one-hot + standardisation) -> classifier.
"""
import json

import joblib
import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from project import CATEGORICAL, MODELS, SEED, make_preprocessor

NAMES = {"LR": "Logistic regression", "SVM": "Support vector machine (RBF)", "RF": "Random forest"}


def build(algo: str, treatment: str, params: dict | None = None) -> Pipeline:
    cw = "balanced" if treatment == "class_weight" else None
    if algo == "LR":
        clf = LogisticRegression(max_iter=3000, class_weight=cw)
    elif algo == "SVM":
        clf = SVC(kernel="rbf", class_weight=cw, cache_size=1000)
    elif algo == "RF":
        clf = RandomForestClassifier(class_weight="balanced_subsample" if cw else None, n_jobs=1, random_state=SEED)
    else:
        raise ValueError(algo)
    steps = []
    if treatment == "smote":
        steps.append(("smote", SMOTENC(categorical_features=CATEGORICAL, sampling_strategy=0.5, random_state=SEED)))
    steps += [("pre", make_preprocessor(scale=True)), ("clf", clf)]
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
    return pipe


def scores(model, X) -> np.ndarray:
    """Continuous score: probability for LR/RF, decision value for the SVM."""
    if isinstance(model.named_steps["clf"], SVC):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def load_selected():
    meta = json.load(open(MODELS / "selected_models.json"))
    return meta, {a: joblib.load(MODELS / m["file"]) for a, m in meta.items()}


def capture_at(y, s, frac=0.2) -> float:
    """Share of all positives found among the top `frac` of cases ranked by score."""
    y = np.asarray(y)
    k = int(np.ceil(frac * len(s)))
    return y[np.argsort(-np.asarray(s))[:k]].sum() / y.sum()
