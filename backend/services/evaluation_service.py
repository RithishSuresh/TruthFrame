"""Service to load and validate stored model evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.core.config import EVALUATION_METRICS_PATH


def load_evaluation_metrics(path: Path = EVALUATION_METRICS_PATH) -> dict[str, Any] | None:
    """Load precomputed evaluation metrics JSON if present and valid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
