# Term-Deposit Subscription: Client Targeting Tool

Streamlit prototype for the course project *Leakage-Free and Interpretable Prediction of Bank
Term-Deposit Subscription* (Wendwesen Endale and Andargachew Asfaw, Addis Ababa University, 2026).

The app uses a random forest trained on 32,940 past contacts from the UCI Bank Marketing dataset
(Moro, Rita & Cortez, 2014; CC BY 4.0). It uses only information available before a call.

* **Predict one client**: probability of subscribing, call recommendation, rank and SHAP explanation
* **Rank a client list**: upload a CSV, rank clients, choose how many to call, download the list
* **Model dashboard**: test-set performance (PR-AUC 0.494, ROC-AUC 0.812) and key charts

Main file for deployment: `app/app.py`

Run locally:
```
pip install -r requirements.txt
python -m streamlit run app/app.py
```
