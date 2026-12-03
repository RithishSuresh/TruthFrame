"""Reproducible evaluation and validation-only calibration analysis for TruthFrame AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

MODEL_PATH = BASE_DIR / "models" / "truthframe_cnn_lstm.keras"
OUTPUT_PATH = BASE_DIR / "models" / "evaluation_metrics.json"
METADATA_DIR = BASE_DIR / "dataset" / "metadata"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"

INCONCLUSIVE_LOW = 0.42
INCONCLUSIVE_HIGH = 0.58


def _safe_logit(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def _compute_split_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    meta_df: pd.DataFrame | None = None,
) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        target_names=["REAL", "FAKE"],
        output_dict=True,
        zero_division=0,
    )
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_prob)

    inconclusive_mask = (y_prob >= INCONCLUSIVE_LOW) & (y_prob <= INCONCLUSIVE_HIGH)
    decided_mask = ~inconclusive_mask
    decided_acc = (
        float(accuracy_score(y_true[decided_mask], y_pred[decided_mask]))
        if np.any(decided_mask)
        else None
    )

    samples = []
    for idx in range(len(y_true)):
        prob = float(y_prob[idx])
        label = int(y_true[idx])
        if INCONCLUSIVE_LOW <= prob <= INCONCLUSIVE_HIGH:
            band_verdict = "INCONCLUSIVE"
        elif prob >= threshold:
            band_verdict = "FAKE"
        else:
            band_verdict = "REAL"

        row_info = {
            "index": idx,
            "filename": str(meta_df.iloc[idx]["filename"]) if meta_df is not None else f"sample_{idx}",
            "pair_id": int(meta_df.iloc[idx]["pair_id"]) if meta_df is not None and "pair_id" in meta_df.columns else None,
            "true_label": "FAKE" if label == 1 else "REAL",
            "predicted_fake_prob": round(prob, 4),
            "predicted_class_at_050": "FAKE" if prob >= threshold else "REAL",
            "band_verdict": band_verdict,
            "correct_at_050": bool((prob >= threshold) == (label == 1)),
        }
        samples.append(row_info)

    return {
        "sample_count": int(len(y_true)),
        "class_distribution": {
            "REAL": int(np.sum(y_true == 0)),
            "FAKE": int(np.sum(y_true == 1)),
        },
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {
            "labels": ["REAL", "FAKE"],
            "matrix": cm.tolist(),
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "classification_report": report,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
            "thresholds": [round(float(x), 4) if np.isfinite(x) else 1.0 for x in roc_thresholds],
        },
        "inconclusive_band_analysis": {
            "low": INCONCLUSIVE_LOW,
            "high": INCONCLUSIVE_HIGH,
            "inconclusive_count": int(np.sum(inconclusive_mask)),
            "decided_count": int(np.sum(decided_mask)),
            "decided_accuracy": round(decided_acc, 4) if decided_acc is not None else None,
        },
        "probability_summary": {
            "min": round(float(np.min(y_prob)), 4),
            "max": round(float(np.max(y_prob)), 4),
            "mean": round(float(np.mean(y_prob)), 4),
            "std": round(float(np.std(y_prob)), 4),
        },
        "samples": samples,
    }


def _evaluate_validation_thresholds(y_val: np.ndarray, p_val: np.ndarray) -> dict:
    """Investigate threshold selection and Platt scaling strictly on validation data (n=16)."""
    candidates = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    sweep = []
    for t in candidates:
        pred = (p_val >= t).astype(int)
        sweep.append(
            {
                "threshold": t,
                "accuracy": round(float(accuracy_score(y_val, pred)), 4),
                "precision": round(float(precision_score(y_val, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, pred, zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_val, pred, zero_division=0)), 4),
            }
        )

    # Fit experimental Platt scaling (logistic regression on validation logits)
    val_logits = _safe_logit(p_val).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0)
    calibrator.fit(val_logits, y_val)
    calibrated_val = calibrator.predict_proba(val_logits)[:, 1]

    return {
        "fitted_on_split": "validation",
        "validation_sample_count": int(len(y_val)),
        "experimental_notice": (
            "Threshold selection and Platt calibration were investigated strictly on the 16-video "
            "validation split (never the test set). Because n=16 is very small, both the INCONCLUSIVE "
            "band [0.42, 0.58] and Platt scaling parameters are strictly experimental."
        ),
        "selected_decision_threshold": 0.50,
        "inconclusive_low": INCONCLUSIVE_LOW,
        "inconclusive_high": INCONCLUSIVE_HIGH,
        "threshold_sweep": sweep,
        "platt_scaling": {
            "coef": round(float(calibrator.coef_[0][0]), 6),
            "intercept": round(float(calibrator.intercept_[0]), 6),
            "validation_brier_raw": round(float(brier_score_loss(y_val, p_val)), 4),
            "validation_brier_calibrated": round(float(brier_score_loss(y_val, calibrated_val)), 4),
        },
    }


def run_evaluation(
    model_path: Path = MODEL_PATH,
    output_path: Path = OUTPUT_PATH,
) -> dict:
    """Run reproducible evaluation on validation and test splits and persist JSON results."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = tf.keras.models.load_model(model_path, compile=False)

    X_val = np.load(PROCESSED_DIR / "X_validation_uint8.npy")
    y_val = np.load(PROCESSED_DIR / "y_validation.npy")
    val_df = pd.read_csv(METADATA_DIR / "validation.csv")

    X_test = np.load(PROCESSED_DIR / "X_test_uint8.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    test_df = pd.read_csv(METADATA_DIR / "test.csv")

    train_df = pd.read_csv(METADATA_DIR / "train.csv")
    audit_df = pd.read_csv(METADATA_DIR / "audit_report.csv")

    p_val = model.predict(X_val, verbose=0).ravel()
    p_test = model.predict(X_test, verbose=0).ravel()

    validation_metrics = _compute_split_metrics(y_val, p_val, threshold=0.50, meta_df=val_df)
    test_metrics = _compute_split_metrics(y_test, p_test, threshold=0.50, meta_df=test_df)
    calibration_study = _evaluate_validation_thresholds(y_val, p_val)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": "TruthFrame_CNN_LSTM",
            "version": "1.0.0",
            "file": "models/truthframe_cnn_lstm.keras",
            "architecture": "MobileNetV2 (ImageNet frozen) + LSTM(128) + Dropout(0.4) + Dense(1, sigmoid)",
            "total_params": int(model.count_params()),
            "input_shape": [10, 224, 224, 3],
            "training_history_available": False,
            "training_history_note": (
                "No saved per-epoch training history file exists in the repository; "
                "metrics below are measured directly from the preserved trained weights."
            ),
        },
        "dataset": {
            "total_videos": int(len(audit_df)),
            "readable_videos": int(audit_df["readable"].sum()),
            "total_pairs": 53,
            "pair_aware_splitting": True,
            "splits": {
                "train": {
                    "videos": int(len(train_df)),
                    "pairs": int(train_df["pair_id"].nunique()),
                    "real": int((train_df["label"] == 0).sum()),
                    "fake": int((train_df["label"] == 1).sum()),
                },
                "validation": {
                    "videos": int(len(val_df)),
                    "pairs": int(val_df["pair_id"].nunique()),
                    "real": int((val_df["label"] == 0).sum()),
                    "fake": int((val_df["label"] == 1).sum()),
                },
                "test": {
                    "videos": int(len(test_df)),
                    "pairs": int(test_df["pair_id"].nunique()),
                    "real": int((test_df["label"] == 0).sum()),
                    "fake": int((test_df["label"] == 1).sum()),
                },
            },
        },
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "calibration_and_thresholds": calibration_study,
        "limitations": [
            "Preliminary benchmark only: the held-out test set contains only 16 videos (8 REAL / 8 FAKE across 8 pairs).",
            "Measured test accuracy at threshold 0.50 is 50.0% (ROC-AUC 0.5469), indicating near-chance generalization on unseen pairs.",
            "Validation split also contains only 16 videos (8 REAL / 8 FAKE), so calibration and INCONCLUSIVE bands are experimental.",
            "MobileNetV2 backbone weights are frozen from ImageNet pretraining, with only temporal LSTM(128) and Dense(1) layers trained on 37 video pairs.",
            "Do not use this model as definitive proof of video authenticity or deepfake manipulation.",
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    result = run_evaluation()
    print(f"Saved evaluation metrics to {OUTPUT_PATH}")
    print(
        f"Test (n={result['test_metrics']['sample_count']}): "
        f"Acc={result['test_metrics']['accuracy']}, "
        f"F1={result['test_metrics']['f1_score']}, "
        f"ROC-AUC={result['test_metrics']['roc_auc']}"
    )
    print(
        f"Validation (n={result['validation_metrics']['sample_count']}): "
        f"Acc={result['validation_metrics']['accuracy']}, "
        f"ROC-AUC={result['validation_metrics']['roc_auc']}"
    )
