# Credit Card Fraud Detection

An end-to-end **machine learning system for detecting fraudulent credit card transactions** — from data preprocessing and class-imbalance handling through model comparison and explainability, deployed as an interactive **Streamlit web app** with per-transaction SHAP explanations.

## Highlights

- **4 resampling strategies** compared head-to-head on the same train split: Random Undersampling, SMOTE, ADASYN, and Class Weights
- **4 gradient-boosting / ensemble models** trained: XGBoost, ExtraTrees, LightGBM, CatBoost (7 model variants total)
- **Best model: ExtraTrees + SMOTE** — PR-AUC **0.824**, Precision **0.935**, Recall **0.758**, F1 **0.837** on the untouched test set
- **Explainable AI (XAI)** — SHAP TreeExplainer with waterfall, summary (beeswarm), and force plots
- **Interactive web app** — upload a CSV of transactions, tune the decision threshold live, browse flagged transactions, and get a SHAP waterfall explanation for any single transaction

## Model Comparison

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **ExtraTrees + SMOTE** ⭐ | **0.935** | 0.758 | **0.837** | 0.964 | **0.823** |
| XGBoost + Class Weights | 0.694 | 0.789 | 0.739 | 0.970 | 0.798 |
| LightGBM + SMOTE | 0.566 | 0.811 | 0.667 | 0.960 | 0.814 |
| CatBoost + SMOTE | 0.370 | 0.821 | 0.510 | 0.966 | 0.757 |
| XGBoost + SMOTE | 0.274 | 0.842 | 0.413 | 0.973 | 0.794 |
| XGBoost + ADASYN | 0.154 | 0.842 | 0.260 | 0.965 | 0.751 |
| XGBoost + Undersampling | 0.050 | 0.863 | 0.094 | 0.980 | 0.700 |

ExtraTrees with SMOTE wins clearly: it catches ~76% of fraud while keeping false alarms low (93.5% of its fraud flags are real fraud). The undersampling variant finds the most fraud but is unusable in practice — 1 in 20 of its alerts is real.

## Pipeline

The notebook ([FINALOK_Credit_Card_Fraud_Detection.ipynb](FINALOK_Credit_Card_Fraud_Detection.ipynb)) runs in five stages:

![ML pipeline diagram](docs/pipeline.svg)

1. **Preprocessing** — load the [credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, 492 fraud = 0.17%), verify no missing values, scale `Time`/`Amount` with `RobustScaler` (V1–V28 are already PCA outputs)
2. **Imbalance handling** — split train/test *before* resampling to avoid leakage, then build 4 balanced training sets (undersample, SMOTE, ADASYN, class weights)
3. **Training** — XGBoost, ExtraTrees, LightGBM, CatBoost across the balanced sets
4. **Evaluation** — Precision / Recall / F1 / ROC-AUC / PR-AUC on the untouched test set; PR-AUC is the deciding metric since classes are heavily skewed
5. **Explainability & export** — SHAP analysis of the best model; export `fraud_model.pkl` + `scaler.pkl` via joblib for the web app

## Web App

[app.py](app.py) is a Streamlit dashboard that:

- Accepts a **CSV upload** of transactions (raw `Time`/`Amount` form or pre-scaled — it detects and normalizes automatically)
- Lets you **tune the fraud threshold** with a slider and watch predictions update live
- Shows **summary metrics** (total / normal / fraud counts, fraud rate)
- Provides a **transaction manager** — filter fraud vs normal, search by ID
- Explains any single transaction with a **SHAP waterfall chart** (red bars push toward fraud, blue toward safe)
- Exports **CSV reports** (all / fraud-only / normal-only)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```
Credit_Card_Fraud_Detection/
├── FINALOK_Credit_Card_Fraud_Detection.ipynb   # full pipeline (5 stages)
├── app.py                                      # Streamlit dashboard
├── fraud_model.pkl                             # trained ExtraTrees model
├── scaler.pkl                                  # RobustScaler for Time/Amount
├── docs/pipeline.svg                           # pipeline diagram
└── requirements.txt
```

## License

This project is licensed under the [MIT License](LICENSE).
