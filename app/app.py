"""Term-deposit subscription prediction: Streamlit decision-support prototype.

Run from the project folder:   python -m streamlit run app/app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project import CATEGORICAL, NUMERIC, PROCESSED, RESULTS, FIGURES, features_target  # noqa: E402
from models import load_selected, scores, NAMES  # noqa: E402

st.set_page_config(page_title="Term-Deposit Targeting", page_icon="🏦", layout="wide")
MODEL_KEY = "RF"  # final model: best on the locked test set (70:15:15 design)


@st.cache_resource
def get_model():
    meta, models = load_selected()
    return models[MODEL_KEY], meta[MODEL_KEY]


@st.cache_data
def reference():
    train = pd.read_csv(PROCESSED / "train.csv")
    X, y = features_target(train)
    return X, y


@st.cache_resource
def explainer(_model):
    import shap
    return shap.TreeExplainer(_model.named_steps["clf"])


model, meta = get_model()
X_ref, y_ref = reference()
ref_scores = np.sort(scores(model, X_ref))
THR = meta["threshold"]
LABELS = {"age": "Age (years)", "job": "Job", "marital": "Marital status", "education": "Education",
          "default": "Credit in default?", "housing": "Housing loan?", "loan": "Personal loan?",
          "contact": "Contact channel", "month": "Month of contact", "day_of_week": "Day of week",
          "campaign": "Contacts in this campaign (incl. this one)", "previous": "Contacts in previous campaigns",
          "poutcome": "Outcome of previous campaign", "pdays": "Days since last contact (previous campaign)",
          "emp.var.rate": "Employment variation rate", "cons.price.idx": "Consumer price index",
          "cons.conf.idx": "Consumer confidence index", "euribor3m": "3-month Euribor rate (%)",
          "nr.employed": "Number of employees (thousands)",
          "prev_contacted": "Contacted in a previous campaign"}


def original(f):
    for c in CATEGORICAL:
        if f.startswith(c + "_"):
            return c
    return f


def explain(row: pd.DataFrame) -> pd.Series:
    pre = model.named_steps["pre"]
    z = pre.transform(row)
    sv = explainer(model).shap_values(z)
    sv = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
    s = pd.Series(sv[0], index=pre.get_feature_names_out())
    return s.groupby(original).sum().sort_values(key=np.abs, ascending=False)


st.title("Term-deposit subscription: client targeting tool")
st.caption(f"Model: {NAMES[MODEL_KEY]} trained on 32,940 past contacts (UCI Bank Marketing data). "
           "Uses only information available before the call; call duration is not used.")
tab1, tab2, tab3 = st.tabs(["Predict one client", "Rank a client list", "Model dashboard"])

with tab1:
    with st.form("client"):
        c1, c2, c3 = st.columns(3)
        v = {}
        with c1:
            st.subheader("Client")
            v["age"] = st.number_input(LABELS["age"], 17, 98, 40)
            for c in ["job", "marital", "education", "default", "housing", "loan"]:
                v[c] = st.selectbox(LABELS[c], sorted(X_ref[c].unique()))
        with c2:
            st.subheader("Campaign")
            for c in ["contact", "month", "day_of_week"]:
                v[c] = st.selectbox(LABELS[c], sorted(X_ref[c].unique()))
            v["campaign"] = st.number_input(LABELS["campaign"], 1, 60, 1)
            v["previous"] = st.number_input(LABELS["previous"], 0, 10, 0)
            v["poutcome"] = st.selectbox(LABELS["poutcome"], ["nonexistent", "failure", "success"])
            never = st.checkbox("Never contacted in a previous campaign", value=True)
            v["pdays"] = -1 if never else st.number_input(LABELS["pdays"], 0, 30, 6)
            v["prev_contacted"] = 0 if never else 1
        with c3:
            st.subheader("Economic context")
            st.caption("Defaults are the training-data medians; set them to current values.")
            for c in ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]:
                v[c] = st.number_input(LABELS[c], value=float(X_ref[c].median()), format="%.3f")
        go = st.form_submit_button("Predict", type="primary")
    if go:
        row = pd.DataFrame([v])[CATEGORICAL + NUMERIC]
        p = float(scores(model, row)[0])
        pct = 100 * np.searchsorted(ref_scores, p) / len(ref_scores)
        m1, m2, m3 = st.columns(3)
        m1.metric("Subscription score", f"{p:.2f}", help="Random-forest score from 0 to 1 (trained with class weights): higher means more likely to subscribe. It is a ranking score, not a calibrated probability.")
        m2.metric("Recommendation", "Call" if p >= THR else "Low priority", help=f"Call when the score is at least {THR:.3f} (threshold chosen on the validation set to maximise F1)")
        m3.metric("Ranking among past clients", f"Top {max(100 - pct, 1):.0f}%")
        import matplotlib.pyplot as plt
        contrib = explain(row).head(8).rename(index=LABELS).iloc[::-1]
        st.markdown("**Main factors behind this prediction** (SHAP: change in the score)")
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.barh(contrib.index, contrib.values, color=["#1F6F8B" if v > 0 else "#B5651D" for v in contrib.values])
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Raises (blue) or lowers (orange) the subscription score")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

with tab2:
    st.write("Upload a CSV with the same columns as the UCI file (any `y` or `duration` column is ignored). "
             "Clients are ranked by subscription score so the campaign can call the most promising first.")
    up = st.file_uploader("Client list (CSV, comma or semicolon separated)", type="csv")
    if up is not None:
        df = pd.read_csv(up, sep=None, engine="python")
        if "prev_contacted" not in df:
            df["prev_contacted"] = (df["pdays"] != 999).astype(int)
            df.loc[df["pdays"] == 999, "pdays"] = -1
        missing = [c for c in CATEGORICAL + NUMERIC if c not in df]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            df["score"] = scores(model, df[CATEGORICAL + NUMERIC])
            df["priority"] = np.where(df["score"] >= THR, "Call", "Low priority")
            df = df.sort_values("score", ascending=False).reset_index(drop=True)
            share = st.slider("Share of the list the campaign can call", 5, 100, 20, 5)
            k = int(np.ceil(share / 100 * len(df)))
            st.metric("Clients to call", f"{k:,} of {len(df):,}")
            if "y" in df:
                yy = (df["y"].astype(str).str.lower().isin(["yes", "1"])).astype(int)
                st.metric("Subscribers reached (known outcomes)", f"{yy.iloc[:k].sum():,} of {yy.sum():,} ({yy.iloc[:k].sum() / max(yy.sum(), 1):.1%})")
            st.dataframe(df.head(k), width="stretch")
            st.download_button("Download ranked list", df.to_csv(index=False), "ranked_clients.csv", "text/csv")

with tab3:
    tr = pd.read_csv(RESULTS / "test_results.csv")
    st.subheader("Performance on the locked test set (15% of the data, 6,177 clients)")
    st.dataframe(tr[["Model", "PR-AUC", "ROC-AUC", "F1", "Precision", "Recall", "Capture@20%"]].round(3), width="stretch", hide_index=True)
    for f, cap in [("04_test_curves.png", "ROC, precision–recall and cumulative gains on the test set"),
                   ("05_shap_summary.png", "What drives the random forest's predictions (SHAP)"),
                   ("01_rates_by_category.png", "Subscription rate by client and campaign attribute"),
                   ("01_time_trend.png", "Subscription rate over time and the Euribor rate")]:
        if (FIGURES / f).exists():
            st.image(str(FIGURES / f), caption=cap)
