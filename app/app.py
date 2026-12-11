"""Term-deposit targeting tool: Streamlit prototype of the course project
'Predictive Modelling of Bank Customer Term-Deposit Subscription Behaviour Using Machine Learning'
(Wendwesen Endale and Andargachew Asfaw, Addis Ababa University, 2026)."""
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from bank_model import CATEGORICAL, ECON, INPUTS, LABELS, NAMES, ROOT, load, prepare, scores, top_percent

st.set_page_config(page_title='Term-Deposit Targeting', page_icon='📞', layout='wide')
MODEL_KEY = 'RF'  # final model: best on the locked test set


@st.cache_resource
def resources():
    meta, models, ref = load()
    ref_scores = np.sort(scores(models[MODEL_KEY], ref))
    rf = models[MODEL_KEY]
    explainer = shap.TreeExplainer(rf.named_steps['clf'])
    return meta, models, ref, ref_scores, explainer


meta, models, X_ref, REF_SCORES, EXPLAINER = resources()
MODEL = models[MODEL_KEY]
THR = meta[MODEL_KEY]['threshold']


def explain(row: pd.DataFrame) -> pd.Series:
    """SHAP contributions of one client, summed over each original attribute's one-hot columns."""
    pre = MODEL.named_steps['pre']
    sv = EXPLAINER.shap_values(pre.transform(row[INPUTS]))
    sv = sv[:, :, 1] if np.ndim(sv) == 3 else (sv[1] if isinstance(sv, list) else sv)
    names = pre.get_feature_names_out()
    orig = [next((c for c in CATEGORICAL if f.startswith(c + '_')), f) for f in names]
    return pd.Series(sv[0], index=orig).groupby(level=0).sum()


# ---------------------------------------------------------------- header and sidebar
st.title('Term-deposit targeting tool')
st.caption(f'Model: {NAMES[MODEL_KEY]} trained on {len(X_ref):,} past contacts (the 70% training set of the UCI Bank Marketing data). '
           'Call duration is not used, because it is known only after the call.')
with st.sidebar:
    st.header('About the model')
    st.markdown(f"""
* **Design:** stratified 70 : 15 : 15 split into training, validation and test sets.
* **Model:** random forest with class weighting, chosen on the validation set.
* **Call threshold:** score ≥ **{THR:.3f}** (maximises F1 on the validation set).
* **Score:** 0 to 1; higher means more likely to subscribe. It ranks clients and is **not** a calibrated probability.
* **Locked test set:** PR-AUC 0.496, ROC-AUC 0.815; calling the top 20% reaches 66.5% of subscribers.
""")
    st.caption('Prototype for a PhD course project (Advanced Data Management and Analytics, AAU). Ongoing work.')

tab1, tab2, tab3 = st.tabs(['Predict one client', 'Rank a client list', 'Model performance'])

# ---------------------------------------------------------------- tab 1
with tab1:
    with st.form('client'):
        c1, c2, c3 = st.columns(3)
        v = {}
        with c1:
            st.subheader('Client')
            v['age'] = st.number_input(LABELS['age'], 17, 98, 40)
            for c in ['job', 'marital', 'education', 'default', 'housing', 'loan']:
                opts = sorted(X_ref[c].unique())
                v[c] = st.selectbox(LABELS[c], opts, index=opts.index('no') if 'no' in opts else 0)
        with c2:
            st.subheader('Campaign')
            for c in ['contact', 'month', 'day_of_week']:
                v[c] = st.selectbox(LABELS[c], sorted(X_ref[c].unique()))
            v['campaign'] = st.number_input(LABELS['campaign'], 1, 60, 1)
            v['previous'] = st.number_input(LABELS['previous'], 0, 10, 0)
            v['poutcome'] = st.selectbox(LABELS['poutcome'], ['nonexistent', 'failure', 'success'])
            never = st.checkbox('Never contacted in a previous campaign', value=True)
            days = st.number_input(LABELS['pdays'] + ' (used only if the box above is unticked)', 0, 30, 6)
        with c3:
            st.subheader('Economy at the time of the call')
            for c in ECON:
                v[c] = st.number_input(LABELS[c], value=float(X_ref[c].median()), format='%.3f')
            st.caption('Defaults are the medians of the training period; enter the current values.')
        submitted = st.form_submit_button('Predict', type='primary')

    if submitted:
        v['pdays'], v['prev_contacted'] = (-1, 0) if never else (int(days), 1)
        row = pd.DataFrame([v])[INPUTS]
        s = float(scores(MODEL, row)[0])
        top = top_percent(s, REF_SCORES)
        m1, m2, m3 = st.columns(3)
        m1.metric('Subscription score', f'{s:.2f}', help='Random-forest score from 0 to 1 (trained with class weights): higher means '
                  'more likely to subscribe. It is a ranking score, not a calibrated probability.')
        m2.metric('Recommendation', 'Call' if s >= THR else 'Low priority',
                  help=f'Call when the score is at least {THR:.3f} (threshold chosen on the validation set to maximise F1).')
        m3.metric('Ranking among past clients', f'Top {top:.0f}%')

        contrib = explain(row).sort_values(key=np.abs, ascending=False).head(8)[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.barh([LABELS.get(i, i) for i in contrib.index], contrib.values, color=['#1F6F8B' if x > 0 else '#B5651D' for x in contrib.values])
        ax.axvline(0, color='black', lw=0.8)
        ax.set_xlabel('Effect on the score (SHAP)')
        ax.set_title('Main reasons for this score: blue raises it, orange lowers it', fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

        with st.expander('Second opinion from the other two models'):
            for a in ['LR', 'SVM']:
                sa = float(scores(models[a], row)[0]); t = meta[a]['threshold']
                st.write(f"**{NAMES[a]}:** score {sa:.3f} (threshold {t:.3f}) → {'Call' if sa >= t else 'Low priority'}")

# ---------------------------------------------------------------- tab 2
with tab2:
    st.markdown('Upload a CSV of clients with the UCI Bank Marketing columns (comma or semicolon separated). '
                'Clients are ranked by subscription score so the campaign can call from the top. '
                'A `duration` column, if present, is ignored; a `y` column, if present, is used to show how many subscribers the ranking would reach.')
    up = st.file_uploader('Client list (CSV)', type='csv')
    use_sample = st.button('Or use the sample of 500 test clients')
    raw = None
    if up is not None:
        text = up.getvalue().decode('utf-8', errors='replace')
        raw = pd.read_csv(io.StringIO(text), sep=None, engine='python')
    elif use_sample:
        raw = pd.read_csv(ROOT / 'data' / 'sample_clients.csv')
    if raw is not None:
        try:
            df = prepare(raw)
            df['score'] = scores(MODEL, df)
            df['recommendation'] = np.where(df['score'] >= THR, 'Call', 'Low priority')
            df = df.sort_values('score', ascending=False).reset_index(drop=True)
            df.insert(0, 'rank', range(1, len(df) + 1))
            n_call = int((df['recommendation'] == 'Call').sum())
            st.success(f'{len(df):,} clients ranked; {n_call:,} recommended for a call (score ≥ {THR:.3f}).')
            if 'y' in df.columns:
                y = df['y'].astype(str).str.strip().str.strip('"').isin(['yes', '1']).astype(int).to_numpy()
                k = int(np.ceil(0.2 * len(df)))
                if y.sum() > 0:
                    st.info(f'Calling the top 20% ({k:,} clients) would reach {y[:k].sum():,} of the {y.sum():,} subscribers '
                            f'({100 * y[:k].sum() / y.sum():.1f}%); random calling would reach about 20%.')
            show = ['rank', 'score', 'recommendation'] + [c for c in ['age', 'job', 'contact', 'month', 'poutcome'] if c in df.columns]
            st.dataframe(df[show].style.format({'score': '{:.3f}'}), width='stretch', height=420)
            st.download_button('Download the ranked list (CSV)', df.to_csv(index=False).encode('utf-8'), 'ranked_clients.csv', 'text/csv')
        except Exception as e:
            st.error(f'Could not score this file: {e}')

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader('Performance on the locked test set (15% of the data, 6,177 clients)')
    res = pd.read_csv(ROOT / 'results' / 'test_results.csv')
    st.dataframe(res, width='stretch', hide_index=True)
    st.caption('Thresholds were chosen on the validation set and applied unchanged to the test set. '
               'No-skill PR-AUC = 0.113 (the subscription rate).')
    st.image(str(ROOT / 'figures' / 'step7_test_curves.png'), caption='ROC, precision–recall and cumulative gains curves on the test set')
    st.image(str(ROOT / 'figures' / 'step7_confusion.png'), caption='Confusion matrices at the thresholds chosen on the validation set')
    st.markdown('**Over time:** models trained only on older calls failed on the newest 15% of calls (ROC-AUC 0.46–0.58); '
                're-trained with more recent calls they recovered to 0.66–0.69. The model must be re-trained before each campaign.')
