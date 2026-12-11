# Term-deposit targeting tool (Streamlit prototype)

Prototype for the course project **"Predictive Modelling of Bank Customer Term-Deposit Subscription Behaviour Using Machine Learning"**
(Wendwesen Endale and Andargachew Asfaw, PhD students, Addis Ababa University; Advanced Data Management and Analytics, instructor Million Meshesa, Assoc. Prof.).

Live app: https://bank-subscription-app.streamlit.app/

## What it does
* **Predict one client**: enter a client's details and get a subscription score (0–1), a Call / Low priority recommendation, the client's ranking among past clients, and the main reasons for the score (SHAP).
* **Rank a client list**: upload a CSV with the UCI Bank Marketing columns and download it ranked by score.
* **Model performance**: results on the locked test set (15% of the data, 6,177 clients).

## Method (experimental design)
* Data: UCI Bank Marketing (bank-additional-full, 41,188 calls; 12 duplicates removed). Call `duration` is excluded (known only after the call).
* Stratified **70 : 15 : 15** split: training (28,822; 5-fold cross-validation for tuning), validation (6,177; choice of imbalance treatment and decision threshold), locked test (6,177; final evaluation, used once).
* 3 algorithms (logistic regression, SVM with RBF kernel, random forest) × 3 imbalance treatments (none, class weighting, SMOTE-NC) = 9 configurations.
* Final model: **random forest with class weighting** (400 trees, depth 16, min leaf 20, max features 0.3), call threshold 0.643.
* Test results: PR-AUC 0.496, ROC-AUC 0.815, F1 0.531; calling the top 20% reaches 66.5% of subscribers.

The score from the class-weighted random forest ranks clients; it is not a calibrated probability.

## Repository layout
```
app/app.py              Streamlit app (main file)
app/bank_model.py       input columns, cleaning rules, loading and scoring
models/                 three saved pipelines + selected_settings.json (thresholds)
data/train_reference.csv  training inputs, used for "Top x%" ranking and form defaults
data/sample_clients.csv   500 test clients in raw UCI format, for the ranking demo
results/test_results.csv  locked test-set results
figures/                test-set curves and confusion matrices
requirements.txt        exact library versions used to train the models
```

## Run locally
```
python -m venv .venv            # Python 3.13
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app/app.py
```

The models were saved with scikit-learn 1.9.1 and imbalanced-learn 0.14.2; other versions may fail to load them.
