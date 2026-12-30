# Credit Card Fraud Detection — End-to-End ANN & Drift Monitor

An end-to-end Artificial Neural Network (ANN) project for credit card fraud detection built on the ULB `creditcard.csv` dataset, featuring leakage-free preprocessing, SMOTE resampling on the training fold only, Optuna hyperparameter tuning (optimizing PR-AUC), validation-tuned thresholding, a Streamlit web app, and automatic data & prediction drift monitoring with persistent logs.

## Project Structure

- `End_to_End_Credit_Card_Fraud_ANN.ipynb` — Executed end-to-end training, tuning, evaluation, and export notebook
- `app.py` — Streamlit web app (Single Transaction, Batch CSV Scoring, and Drift & Logs Monitor tabs)
- `drift_monitor.py` — PSI & z-score data/prediction drift engine and log writer (`logs/`)
- `model.keras` & `model_weights.npz` — Trained Keras ANN model and portable NumPy inference weights
- `preprocessor.pkl` & `preprocessor_params.json` — Fitted `ColumnTransformer` (`RobustScaler` + `StandardScaler`) and portable JSON parameters
- `model_config.json` — Tuned decision threshold (`0.95`), feature list, best hyperparameters, test metrics, and demo presets
- `drift_baseline.json` — Training feature distributions and validation score baseline for drift detection
- `requirements.txt` — Lightweight Streamlit Cloud runtime dependencies (Python 3.12–3.14 compatible)
- `requirements-train.txt` — Full training & notebook dependencies (includes `tensorflow`, `imbalanced-learn`, `optuna`)

## Model Summary

- **Dataset**: 283,726 unique transactions (`0.1667%` fraud after removing 1,081 duplicates)
- **Split**: Stratified 64% Train / 16% Validation / 20% Test
- **Imbalance Handling**: `SMOTE(sampling_strategy=0.2)` on training fold only
- **Test Performance** (tuned threshold `0.95`):
  - **PR-AUC**: `0.7299`
  - **ROC-AUC**: `0.9649`
  - **Fraud Precision / Recall / F1**: `0.7551` / `0.7789` / `0.7668`

> **Note:** `creditcard.csv` (150 MB) is excluded via `.gitignore` due to GitHub's 100 MB file limit. It is only needed if you want to re-run `End_to_End_Credit_Card_Fraud_ANN.ipynb` from scratch; the Streamlit app runs directly using the saved artifacts.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

For re-running the training notebook:
```bash
pip install -r requirements-train.txt
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (`main` branch).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, select `Vishwa-101/ANN`, branch `main`, and main file path `app.py`, then click **Deploy**.
