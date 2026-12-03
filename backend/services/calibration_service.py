"""Experimental uncertainty estimation and validation-based threshold interpretation."""

from __future__ import annotations

import math
from typing import Any

from backend.core.config import (
    DEFAULT_DECISION_THRESHOLD,
    DEFAULT_INCONCLUSIVE_HIGH,
    DEFAULT_INCONCLUSIVE_LOW,
)
from backend.schemas.analysis import UncertaintyInfo, VerdictType


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _safe_logit(p: float) -> float:
    clipped = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(clipped / (1.0 - clipped))


def interpret_prediction(
    raw_fake_prob: float,
    evaluation_data: dict[str, Any] | None = None,
) -> tuple[VerdictType, str, UncertaintyInfo]:
    """
    Interpret raw sigmoid probability into REAL, FAKE, or INCONCLUSIVE using
    validation-derived experimental bands and honest reliability disclosures.
    """
    calib_cfg = (evaluation_data or {}).get("calibration_and_thresholds", {})
    decision_threshold = float(
        calib_cfg.get("selected_decision_threshold", DEFAULT_DECISION_THRESHOLD)
    )
    inconclusive_low = float(
        calib_cfg.get("inconclusive_low", DEFAULT_INCONCLUSIVE_LOW)
    )
    inconclusive_high = float(
        calib_cfg.get("inconclusive_high", DEFAULT_INCONCLUSIVE_HIGH)
    )

    platt_cfg = calib_cfg.get("platt_scaling", {})
    if "coef" in platt_cfg and "intercept" in platt_cfg:
        coef = float(platt_cfg["coef"])
        intercept = float(platt_cfg["intercept"])
        calibrated_prob = _sigmoid(coef * _safe_logit(raw_fake_prob) + intercept)
        calib_method = "Experimental Platt Scaling (fitted on 16 validation videos)"
    else:
        calibrated_prob = raw_fake_prob
        calib_method = "Unadjusted raw sigmoid output (experimental fallback)"

    raw_prediction = "FAKE" if raw_fake_prob >= decision_threshold else "REAL"
    is_inconclusive = inconclusive_low <= raw_fake_prob <= inconclusive_high
    margin = abs(raw_fake_prob - decision_threshold)

    if is_inconclusive:
        verdict: VerdictType = "INCONCLUSIVE"
        uncertainty_level = "High Uncertainty"
        interpretation = (
            f"Raw FAKE probability ({raw_fake_prob * 100:.2f}%) falls inside the experimental "
            f"inconclusive band [{inconclusive_low:.2f}, {inconclusive_high:.2f}]. Evidence from the "
            f"10-frame sequence is ambiguous (raw binary leaning: {raw_prediction}); treat as inconclusive."
        )
    elif margin < 0.20:
        verdict = raw_prediction
        uncertainty_level = "Moderate Uncertainty"
        interpretation = (
            f"Model leans {verdict} ({max(raw_fake_prob, 1.0 - raw_fake_prob) * 100:.2f}% score), "
            f"but lies within {margin * 100:.1f} percentage points of the 50% boundary. "
            "Prediction score reflects model output strength, NOT verified real-world accuracy."
        )
    else:
        verdict = raw_prediction
        uncertainty_level = "Lower Uncertainty"
        interpretation = (
            f"Model leans {verdict} ({max(raw_fake_prob, 1.0 - raw_fake_prob) * 100:.2f}% score) "
            "outside the experimental inconclusive zone. However, model confidence is not a guarantee "
            "of real-world accuracy given the small 106-video training/evaluation corpus."
        )

    limitations = [
        "Preliminary generalization: measured accuracy is 50.0% on the 16-video held-out test split (ROC-AUC 0.5469).",
        "Experimental threshold band [0.42, 0.58] and Platt scaling were derived strictly on 16 validation videos and are not statistically calibrated for production.",
        "Prediction confidence reflects distance from the model sigmoid boundary, NOT verified real-world detection accuracy.",
        "The model analyzes only 10 evenly spaced 224x224 RGB frames without audio, lip-sync, or container metadata forensics.",
    ]

    info = UncertaintyInfo(
        raw_fake_probability=round(raw_fake_prob, 4),
        calibrated_fake_probability=round(calibrated_prob, 4),
        calibration_method=calib_method,
        calibration_note=(
            "Experimental calibration only: fitted on n=16 validation videos; test split was never used for tuning."
        ),
        decision_threshold=decision_threshold,
        inconclusive_low=inconclusive_low,
        inconclusive_high=inconclusive_high,
        is_inconclusive=is_inconclusive,
        margin_from_boundary=round(margin, 4),
        uncertainty_level=uncertainty_level,
        interpretation=interpretation,
        limitations=limitations,
    )
    return verdict, raw_prediction, info
