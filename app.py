import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import streamlit as st

from drift_monitor import (
    clear_logs,
    evaluate_batch_drift,
    evaluate_single_drift,
    load_baseline,
    load_logs,
    log_inference_event,
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Fraud Detector",
    page_icon="💳",
    layout="centered",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class PortablePreprocessor:
    """Pure-NumPy fallback matching the fitted RobustScaler + StandardScaler pipeline."""

    def __init__(self, params: dict):
        self.robust_cols = params["robust_cols"]
        self.robust_center = np.asarray(params["robust_center"], dtype=np.float64)
        self.robust_scale = np.asarray(params["robust_scale"], dtype=np.float64)
        self.std_cols = params["std_cols"]
        self.std_mean = np.asarray(params["std_mean"], dtype=np.float64)
        self.std_scale = np.asarray(params["std_scale"], dtype=np.float64)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        x_rob = (df[self.robust_cols].to_numpy(dtype=np.float64) - self.robust_center) / self.robust_scale
        x_std = (df[self.std_cols].to_numpy(dtype=np.float64) - self.std_mean) / self.std_scale
        return np.hstack([x_rob, x_std])


class NumpyANNModel:
    """Pure-NumPy inference model using exact weights exported from model.keras."""

    def __init__(self, weights_path: str):
        data = np.load(weights_path, allow_pickle=False)
        self.w0 = data["w0"].astype(np.float64)
        self.b0 = data["b0"].astype(np.float64)
        self.gamma = data["gamma"].astype(np.float64)
        self.beta = data["beta"].astype(np.float64)
        self.moving_mean = data["moving_mean"].astype(np.float64)
        self.moving_variance = data["moving_variance"].astype(np.float64)
        self.bn_epsilon = float(data["bn_epsilon"][0])
        self.w1 = data["w1"].astype(np.float64)
        self.b1 = data["b1"].astype(np.float64)
        self.act0 = str(data["act0"][0])

    def predict(self, X: np.ndarray, batch_size: int = 512, verbose: int = 0) -> np.ndarray:
        h = np.asarray(X, dtype=np.float64) @ self.w0 + self.b0
        if self.act0 == "tanh":
            h = np.tanh(h)
        elif self.act0 == "relu":
            h = np.maximum(h, 0.0)
        h = self.gamma * (h - self.moving_mean) / np.sqrt(self.moving_variance + self.bn_epsilon) + self.beta
        logits = h @ self.w1 + self.b1
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        return probs


# ── Load artefacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    # Load preprocessor (pickle first, portable JSON fallback across Python/sklearn versions)
    prep_pkl = os.path.join(BASE_DIR, "preprocessor.pkl")
    prep_json = os.path.join(BASE_DIR, "preprocessor_params.json")
    try:
        with open(prep_pkl, "rb") as f:
            preprocessor = pickle.load(f)
    except Exception:
        with open(prep_json, "r", encoding="utf-8") as f:
            preprocessor = PortablePreprocessor(json.load(f))

    # Load model (NumPy weights for fast & Python-3.14-safe inference, or Keras fallback)
    weights_npz = os.path.join(BASE_DIR, "model_weights.npz")
    keras_path = os.path.join(BASE_DIR, "model.keras")
    if os.path.exists(weights_npz):
        model = NumpyANNModel(weights_npz)
    else:
        import tensorflow as tf
        model = tf.keras.models.load_model(keras_path)

    config_path = os.path.join(BASE_DIR, "model_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
    else:
        config = {"best_threshold": 0.5, "samples": {}}

    baseline = load_baseline(BASE_DIR)
    return preprocessor, model, config, baseline


try:
    preprocessor, model, config, baseline = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    load_error = str(e)


def engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Derive Hour and Log_Amount from raw Time and Amount columns."""
    out = pd.DataFrame()
    out["Amount"] = df_raw["Amount"].astype(float)
    out["Log_Amount"] = np.log1p(np.maximum(out["Amount"], 0.0))
    out["Hour"] = (df_raw["Time"].astype(float) // 3600) % 24
    for i in range(1, 29):
        out[f"V{i}"] = df_raw[f"V{i}"].astype(float)
    return out


def render_drift_banner(drift_report: dict) -> None:
    """Render concise drift alert banner based on report status."""
    status = drift_report.get("status", "UNKNOWN")
    summary = drift_report.get("summary", "")
    if status == "OK":
        st.info(f"🛡️ **Drift Check (OK):** {summary}")
    elif status == "WARNING":
        st.warning(f"⚠️ **Drift Check (WARNING):** {summary}")
    elif status == "DRIFT":
        st.error(f"🚨 **Drift Check (DRIFT):** {summary}")
    else:
        st.caption(f"Drift Check ({status}): {summary}")


# ── UI Header ──────────────────────────────────────────────────────────────────
st.title("💳 Credit Card Fraud Detection")
st.markdown(
    "Enter transaction details or upload a CSV batch to check whether a transaction is "
    "**fraudulent (suspicious)** or **legitimate**, with automatic data & prediction drift logging."
)

if not artifacts_loaded:
    st.error(
        f"⚠️ Could not load model artefacts. "
        f"Make sure `preprocessor.pkl` / `preprocessor_params.json` and "
        f"`model_weights.npz` / `model.keras` are in the same directory as this script.\n\n`{load_error}`"
    )
    st.stop()

default_threshold = float(config.get("best_threshold", 0.5))
samples = config.get("samples", {})

st.divider()

tab_single, tab_batch, tab_monitor = st.tabs([
    "🔍 Single Transaction",
    "📂 Batch CSV Scoring",
    "📊 Drift & Logs Monitor",
])

# ── Tab 1: Single Transaction ──────────────────────────────────────────────────
with tab_single:
    if "preset_loaded" not in st.session_state:
        st.session_state["Time"] = 43200.0
        st.session_state["Amount"] = 50.0
        for i in range(1, 29):
            st.session_state[f"V{i}"] = 0.0
        st.session_state["preset_loaded"] = True

    if samples:
        st.caption("Quick-fill a representative sample from the dataset or enter custom values:")
        pcol1, pcol2, pcol3 = st.columns(3)
        with pcol1:
            if st.button("Load Sample Legitimate", use_container_width=True) and "legitimate" in samples:
                for k, v in samples["legitimate"].items():
                    st.session_state[k] = float(v)
                st.rerun()
        with pcol2:
            if st.button("Load Sample Fraud", use_container_width=True) and "fraud" in samples:
                for k, v in samples["fraud"].items():
                    st.session_state[k] = float(v)
                st.rerun()
        with pcol3:
            if st.button("Reset to Zeros", use_container_width=True):
                st.session_state["Time"] = 43200.0
                st.session_state["Amount"] = 50.0
                for i in range(1, 29):
                    st.session_state[f"V{i}"] = 0.0
                st.rerun()

    with st.form("transaction_form"):
        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input(
                "Transaction Amount ($)",
                min_value=0.0,
                step=1.0,
                format="%.2f",
                key="Amount",
                help="Transaction monetary value",
            )
        with col2:
            tx_time = st.number_input(
                "Time (seconds since first transaction)",
                min_value=0.0,
                step=60.0,
                format="%.1f",
                key="Time",
                help="Used to derive Hour of Day = (Time // 3600) % 24",
            )

        with st.expander("PCA Features (V1–V28)", expanded=False):
            v_cols = st.columns(4)
            v_values = {}
            for i in range(1, 29):
                with v_cols[(i - 1) % 4]:
                    v_values[f"V{i}"] = st.number_input(
                        f"V{i}",
                        step=0.1,
                        format="%.4f",
                        key=f"V{i}",
                    )

        threshold = st.slider(
            "Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=min(max(default_threshold, 0.05), 0.95),
            step=0.05,
            help="Lower threshold → higher recall (catches more fraud, more false alarms)",
        )

        submitted = st.form_submit_button("🔍 Analyse Transaction", use_container_width=True)

    if submitted:
        raw_row = {"Time": tx_time, "Amount": amount, **v_values}
        features_df = engineer_features(pd.DataFrame([raw_row]))

        try:
            t0 = time.perf_counter()
            X_transformed = preprocessor.transform(features_df)
            prob = float(model.predict(X_transformed, verbose=0)[0][0])
            latency_ms = (time.perf_counter() - t0) * 1000.0
            prediction = int(prob >= threshold)

            drift_report = evaluate_single_drift(features_df, prob, prediction, baseline)
            log_inference_event(
                BASE_DIR,
                mode="single",
                threshold=threshold,
                probs=np.array([prob]),
                preds=np.array([prediction]),
                latency_ms=latency_ms,
                drift_report=drift_report,
            )

            st.divider()
            st.subheader("Result")

            col_r1, col_r2, col_r3 = st.columns(3)
            with col_r1:
                st.metric("Fraud Probability", f"{prob:.2%}")
            with col_r2:
                st.metric("Amount", f"${amount:,.2f}")
            with col_r3:
                st.metric("Hour of Day", f"{int(features_df['Hour'].iloc[0]):02d}:00")

            if prediction == 1:
                st.error(
                    f"🚨 **FRAUDULENT** — This transaction has been flagged as "
                    f"potential credit card fraud (probability: {prob:.2%}, "
                    f"threshold: {threshold:.2f}).",
                    icon="🚨",
                )
            else:
                st.success(
                    f"✅ **LEGITIMATE** — This transaction appears normal "
                    f"(fraud probability: {prob:.2%}, threshold: {threshold:.2f}).",
                    icon="✅",
                )

            render_drift_banner(drift_report)

            with st.expander("View drift details (Top feature z-scores vs training)"):
                details = drift_report.get("feature_details", [])
                if details:
                    st.dataframe(pd.DataFrame(details), use_container_width=True)

            with st.expander("View computed features"):
                st.dataframe(features_df, use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ── Tab 2: Batch CSV Scoring ───────────────────────────────────────────────────
with tab_batch:
    st.subheader("Score a CSV Batch")
    st.markdown(
        "Upload a CSV file with columns `Time`, `V1`–`V28`, and `Amount` "
        "(such as a subset of `creditcard.csv`)."
    )

    batch_threshold = st.slider(
        "Batch Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=min(max(default_threshold, 0.05), 0.95),
        step=0.05,
        key="batch_thr",
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            required_cols = {"Time", "Amount", *[f"V{i}" for i in range(1, 29)]}
            missing = sorted(required_cols - set(batch_df.columns))
            if missing:
                st.error(f"Missing required columns: {', '.join(missing)}")
            else:
                t0 = time.perf_counter()
                feat_df = engineer_features(batch_df)
                X_batch_t = preprocessor.transform(feat_df)
                probs = model.predict(X_batch_t, batch_size=1024, verbose=0).ravel()
                latency_ms = (time.perf_counter() - t0) * 1000.0
                preds = (probs >= batch_threshold).astype(int)

                drift_report = evaluate_batch_drift(feat_df, probs, batch_threshold, baseline)

                batch_key = f"{uploaded_file.name}:{uploaded_file.size}:{batch_threshold:.2f}:{len(batch_df)}"
                if st.session_state.get("last_logged_batch_key") != batch_key:
                    log_inference_event(
                        BASE_DIR,
                        mode="batch",
                        threshold=batch_threshold,
                        probs=probs,
                        preds=preds,
                        latency_ms=latency_ms,
                        drift_report=drift_report,
                    )
                    st.session_state["last_logged_batch_key"] = batch_key

                result_df = batch_df.copy()
                result_df["Fraud_Probability"] = np.round(probs, 6)
                result_df["Predicted_Class"] = preds

                n_total = len(result_df)
                n_flagged = int(preds.sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("Transactions Scored", f"{n_total:,}")
                c2.metric("Flagged Fraud", f"{n_flagged:,}")
                c3.metric("Flagged Rate", f"{(n_flagged / max(n_total, 1)):.2%}")

                render_drift_banner(drift_report)

                if drift_report.get("mode") == "batch":
                    d1, d2, d3 = st.columns(3)
                    d1.metric("Max Feature PSI", f"{drift_report.get('max_psi', 0.0):.4f}")
                    d2.metric("Prediction PSI", f"{drift_report.get('prediction_psi', 0.0):.4f}")
                    d3.metric(
                        "Baseline Flagged Rate",
                        f"{drift_report.get('baseline_flagged_rate', 0.0):.2%}",
                    )

                with st.expander("View Feature Drift Breakdown (PSI & Mean Shift)"):
                    f_details = drift_report.get("feature_details", [])
                    if f_details:
                        st.dataframe(pd.DataFrame(f_details), use_container_width=True)

                st.dataframe(
                    result_df.sort_values("Fraud_Probability", ascending=False).head(100),
                    use_container_width=True,
                )

                csv_bytes = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Scored CSV",
                    data=csv_bytes,
                    file_name="scored_transactions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as e:
            st.error(f"Batch scoring failed: {e}")

# ── Tab 3: Drift & Logs Monitor ────────────────────────────────────────────────
with tab_monitor:
    st.subheader("Data & Prediction Drift Monitor")
    st.caption(
        "Persisted logs are saved under `logs/predictions.jsonl`, `logs/drift_reports.jsonl`, "
        "and `logs/drift_monitor.log`."
    )

    pred_df, reports, text_log = load_logs(BASE_DIR)

    if pred_df.empty:
        st.info(
            "No inference events logged yet. Run a prediction in **Single Transaction** "
            "or **Batch CSV Scoring** to start recording drift logs."
        )
    else:
        total_runs = len(pred_df)
        total_tx = int(pred_df["n_transactions"].sum())
        alert_runs = int(pred_df["drift_status"].isin(["WARNING", "DRIFT"]).sum())
        avg_latency = float(pred_df["latency_ms"].mean())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Logged Runs", f"{total_runs:,}")
        m2.metric("Transactions Scored", f"{total_tx:,}")
        m3.metric("Drift / Warning Runs", f"{alert_runs:,}")
        m4.metric("Avg Latency", f"{avg_latency:.1f} ms")

        st.markdown("#### Prediction & Flagged Rate Trend")
        chart_df = pred_df[["mean_prob", "flagged_rate"]].reset_index(drop=True)
        st.line_chart(chart_df)

        if reports:
            latest = reports[-1]
            st.markdown(
                f"#### Latest Drift Report (`{latest.get('timestamp', '')}` — "
                f"Status: **{latest.get('status', 'UNKNOWN')}**)"
            )
            latest_details = latest.get("feature_details", [])
            if latest_details:
                ldf = pd.DataFrame(latest_details)
                metric_col = "psi" if "psi" in ldf.columns else "abs_z"
                top_ldf = ldf.head(12).set_index("feature")[[metric_col]]
                st.bar_chart(top_ldf)
                with st.expander("Inspect latest drift feature table"):
                    st.dataframe(ldf, use_container_width=True)

        st.markdown("#### Recent Inference & Drift Logs")
        st.dataframe(
            pred_df.iloc[::-1].reset_index(drop=True),
            use_container_width=True,
        )

        with st.expander("View Raw Text Log (`logs/drift_monitor.log`)"):
            tail_lines = "\n".join(text_log.strip().splitlines()[-50:])
            st.code(tail_lines or "(empty)", language="text")

        act1, act2 = st.columns(2)
        with act1:
            st.download_button(
                "⬇️ Download Prediction Logs (CSV)",
                data=pred_df.to_csv(index=False).encode("utf-8"),
                file_name="prediction_drift_logs.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with act2:
            if st.button("🗑️ Clear Saved Logs", use_container_width=True):
                clear_logs(BASE_DIR)
                st.session_state.pop("last_logged_batch_key", None)
                st.rerun()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.divider()
pr_auc = config.get("test_pr_auc")
roc_auc = config.get("test_roc_auc")
metrics_note = (
    f" | Test PR-AUC: {pr_auc:.4f}, ROC-AUC: {roc_auc:.4f}"
    if pr_auc is not None and roc_auc is not None
    else ""
)
st.caption(
    "Model: Optuna-tuned Keras ANN trained on creditcard.csv with RobustScaler/StandardScaler "
    f"preprocessing and SMOTE oversampling (train fold only){metrics_note}."
)
