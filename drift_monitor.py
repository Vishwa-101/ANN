import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

LOGS_DIR_NAME = "logs"
PREDICTIONS_LOG_FILE = "predictions.jsonl"
DRIFT_REPORTS_FILE = "drift_reports.jsonl"
TEXT_LOG_FILE = "drift_monitor.log"
BASELINE_FILE = "drift_baseline.json"


def _ensure_logs_dir(base_dir: str) -> str:
    logs_dir = os.path.join(base_dir, LOGS_DIR_NAME)
    os.makedirs(logs_dir, exist_ok=True)
    return logs_dir


def load_baseline(base_dir: str) -> Optional[Dict[str, Any]]:
    """Load training reference statistics for drift detection."""
    path = os.path.join(base_dir, BASELINE_FILE)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_psi(values: np.ndarray, edges: List[float], expected_props: List[float]) -> float:
    """Compute Population Stability Index (PSI) using training bin edges."""
    if len(values) == 0:
        return 0.0
    counts, _ = np.histogram(values, bins=edges)
    actual_props = counts / max(len(values), 1)
    actual_props = np.clip(actual_props, 1e-4, None)
    actual_props = actual_props / actual_props.sum()

    expected = np.clip(np.asarray(expected_props, dtype=float), 1e-4, None)
    expected = expected / expected.sum()

    psi = np.sum((actual_props - expected) * np.log(actual_props / expected))
    return float(max(psi, 0.0))


def evaluate_single_drift(
    features_df: pd.DataFrame,
    prob: float,
    pred: int,
    baseline: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Check a single transaction against training feature ranges and z-scores."""
    if baseline is None:
        return {
            "mode": "single",
            "status": "UNKNOWN",
            "summary": "No drift_baseline.json found.",
            "max_abs_z": 0.0,
            "max_psi": None,
            "prediction_psi": None,
            "anomalous_features": [],
            "feature_details": [],
        }

    row = features_df.iloc[0]
    feat_stats = baseline["features"]
    details = []
    anomalous = []

    for col, stats in feat_stats.items():
        if col not in row:
            continue
        val = float(row[col])
        mean = float(stats["mean"])
        std = float(max(stats["std"], 1e-6))
        z_score = (val - mean) / std
        abs_z = abs(z_score)
        out_of_range = bool(val < stats["min"] or val > stats["max"])

        entry = {
            "feature": col,
            "value": round(val, 4),
            "train_mean": round(mean, 4),
            "train_std": round(std, 4),
            "z_score": round(z_score, 3),
            "abs_z": round(abs_z, 3),
            "out_of_range": out_of_range,
        }
        details.append(entry)
        if abs_z >= 3.0 or out_of_range:
            anomalous.append(entry)

    details.sort(key=lambda x: x["abs_z"], reverse=True)
    anomalous.sort(key=lambda x: x["abs_z"], reverse=True)
    max_abs_z = details[0]["abs_z"] if details else 0.0

    # Note: genuine fraud samples naturally deviate on PCA features (V4, V11, V14, etc.),
    # so anomalous z-scores indicate out-of-distribution inputs relative to typical training traffic.
    if max_abs_z >= 6.0 or len(anomalous) >= 6:
        status = "DRIFT"
    elif max_abs_z >= 3.0 or len(anomalous) >= 1:
        status = "WARNING"
    else:
        status = "OK"

    top_names = [f"{d['feature']} (z={d['z_score']:+.2f})" for d in anomalous[:5]]
    summary = (
        f"Anomalous feature shift on {', '.join(top_names)}"
        if top_names
        else "All 31 features within normal training range (|z| < 3.0)."
    )

    return {
        "mode": "single",
        "status": status,
        "summary": summary,
        "max_abs_z": round(float(max_abs_z), 3),
        "max_psi": None,
        "prediction_psi": None,
        "prob": round(float(prob), 6),
        "pred": int(pred),
        "anomalous_count": len(anomalous),
        "anomalous_features": anomalous[:10],
        "feature_details": details[:15],
    }


def evaluate_batch_drift(
    features_df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    baseline: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute feature PSI, mean z-shift, and prediction drift for a batch."""
    if baseline is None:
        return {
            "mode": "batch",
            "status": "UNKNOWN",
            "summary": "No drift_baseline.json found.",
            "max_abs_z": 0.0,
            "max_psi": 0.0,
            "prediction_psi": 0.0,
            "drifted_features": [],
            "feature_details": [],
        }

    if len(features_df) == 1:
        pred = int(probs[0] >= threshold)
        return evaluate_single_drift(features_df, float(probs[0]), pred, baseline)

    feat_stats = baseline["features"]
    details = []
    drifted = []

    for col, stats in feat_stats.items():
        if col not in features_df.columns:
            continue
        vals = features_df[col].to_numpy(dtype=float)
        psi = compute_psi(vals, stats["psi_edges"], stats["psi_props"])
        batch_mean = float(np.mean(vals))
        batch_std = float(np.std(vals))
        train_mean = float(stats["mean"])
        train_std = float(max(stats["std"], 1e-6))
        mean_shift_z = abs(batch_mean - train_mean) / train_std

        if psi >= 0.25:
            feat_status = "DRIFT"
        elif psi >= 0.10 or mean_shift_z >= 2.0:
            feat_status = "WARNING"
        else:
            feat_status = "OK"

        entry = {
            "feature": col,
            "psi": round(psi, 4),
            "mean_shift_z": round(mean_shift_z, 3),
            "batch_mean": round(batch_mean, 4),
            "train_mean": round(train_mean, 4),
            "batch_std": round(batch_std, 4),
            "train_std": round(train_std, 4),
            "status": feat_status,
        }
        details.append(entry)
        if feat_status != "OK":
            drifted.append(entry)

    details.sort(key=lambda x: x["psi"], reverse=True)
    drifted.sort(key=lambda x: x["psi"], reverse=True)

    max_psi = details[0]["psi"] if details else 0.0
    max_mean_z = max((d["mean_shift_z"] for d in details), default=0.0)

    pred_base = baseline["prediction_baseline"]
    pred_psi = compute_psi(probs, pred_base["psi_edges"], pred_base["psi_props"])
    batch_flagged_rate = float(np.mean(probs >= threshold))
    base_flagged_rate = float(pred_base["flagged_rate"])

    if max_psi >= 0.25 or pred_psi >= 0.25:
        status = "DRIFT"
    elif max_psi >= 0.10 or pred_psi >= 0.10 or max_mean_z >= 2.0:
        status = "WARNING"
    else:
        status = "OK"

    top_names = [f"{d['feature']} (PSI={d['psi']:.3f})" for d in drifted[:5]]
    summary = (
        f"Feature/prediction shift detected: {', '.join(top_names)}"
        if top_names
        else f"Batch distribution matches training baseline (max PSI={max_psi:.3f}, pred PSI={pred_psi:.3f})."
    )

    return {
        "mode": "batch",
        "status": status,
        "summary": summary,
        "n_samples": int(len(features_df)),
        "max_psi": round(float(max_psi), 4),
        "max_abs_z": round(float(max_mean_z), 3),
        "prediction_psi": round(float(pred_psi), 4),
        "batch_mean_prob": round(float(np.mean(probs)), 6),
        "baseline_mean_prob": round(float(pred_base["mean_prob"]), 6),
        "batch_flagged_rate": round(batch_flagged_rate, 6),
        "baseline_flagged_rate": round(base_flagged_rate, 6),
        "drifted_count": len(drifted),
        "drifted_features": drifted[:15],
        "feature_details": details,
    }


def log_inference_event(
    base_dir: str,
    mode: str,
    threshold: float,
    probs: np.ndarray,
    preds: np.ndarray,
    latency_ms: float,
    drift_report: Dict[str, Any],
) -> Tuple[str, str]:
    """Append structured JSONL logs and a readable text log line under logs/."""
    logs_dir = _ensure_logs_dir(base_dir)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

    probs_arr = np.asarray(probs, dtype=float).ravel()
    preds_arr = np.asarray(preds, dtype=int).ravel()
    n_tx = int(len(probs_arr))
    flagged = int(preds_arr.sum())

    if mode == "single":
        top_feats = [d["feature"] for d in drift_report.get("anomalous_features", [])[:5]]
    else:
        top_feats = [d["feature"] for d in drift_report.get("drifted_features", [])[:5]]

    pred_record = {
        "timestamp": timestamp,
        "mode": mode,
        "n_transactions": n_tx,
        "threshold": round(float(threshold), 3),
        "mean_prob": round(float(np.mean(probs_arr)), 6),
        "max_prob": round(float(np.max(probs_arr)), 6),
        "flagged_count": flagged,
        "flagged_rate": round(float(flagged / max(n_tx, 1)), 6),
        "latency_ms": round(float(latency_ms), 2),
        "drift_status": drift_report.get("status", "UNKNOWN"),
        "max_psi": drift_report.get("max_psi"),
        "max_abs_z": drift_report.get("max_abs_z"),
        "prediction_psi": drift_report.get("prediction_psi"),
        "top_drifted_features": ", ".join(top_feats) if top_feats else "None",
    }

    report_record = {
        "timestamp": timestamp,
        **drift_report,
    }

    pred_path = os.path.join(logs_dir, PREDICTIONS_LOG_FILE)
    report_path = os.path.join(logs_dir, DRIFT_REPORTS_FILE)
    text_path = os.path.join(logs_dir, TEXT_LOG_FILE)

    with open(pred_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(pred_record) + "\n")

    with open(report_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(report_record) + "\n")

    log_line = (
        f"[{timestamp}] mode={mode} n={n_tx} thr={threshold:.2f} "
        f"mean_prob={pred_record['mean_prob']:.4f} flagged={flagged} "
        f"latency_ms={pred_record['latency_ms']:.1f} "
        f"drift_status={pred_record['drift_status']} "
        f"max_psi={pred_record['max_psi']} max_z={pred_record['max_abs_z']} "
        f"top_features=[{pred_record['top_drifted_features']}]\n"
    )
    with open(text_path, "a", encoding="utf-8") as f:
        f.write(log_line)

    return pred_path, report_path


def load_logs(base_dir: str) -> Tuple[pd.DataFrame, List[Dict[str, Any]], str]:
    """Load prediction logs, drift reports, and raw text log tail."""
    logs_dir = os.path.join(base_dir, LOGS_DIR_NAME)
    pred_path = os.path.join(logs_dir, PREDICTIONS_LOG_FILE)
    report_path = os.path.join(logs_dir, DRIFT_REPORTS_FILE)
    text_path = os.path.join(logs_dir, TEXT_LOG_FILE)

    if os.path.exists(pred_path):
        rows = []
        with open(pred_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        pred_df = pd.DataFrame(rows)
    else:
        pred_df = pd.DataFrame()

    reports: List[Dict[str, Any]] = []
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    reports.append(json.loads(line))

    text_log = ""
    if os.path.exists(text_path):
        with open(text_path, "r", encoding="utf-8") as f:
            text_log = f.read()

    return pred_df, reports, text_log


def clear_logs(base_dir: str) -> None:
    """Delete persisted log files under logs/."""
    logs_dir = os.path.join(base_dir, LOGS_DIR_NAME)
    for fname in (PREDICTIONS_LOG_FILE, DRIFT_REPORTS_FILE, TEXT_LOG_FILE):
        fpath = os.path.join(logs_dir, fname)
        if os.path.exists(fpath):
            os.remove(fpath)
