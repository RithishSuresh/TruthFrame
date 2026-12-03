"""Model evaluation metrics endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from backend.services.evaluation_service import load_evaluation_metrics

router = APIRouter(prefix="/api/evaluation", tags=["Model Evaluation"])


@router.get("")
def get_evaluation_metrics(request: Request) -> dict[str, Any]:
    """Return verified model evaluation results calculated on validation and test splits."""
    data = load_evaluation_metrics(request.app.state.evaluation_path)
    if data is None:
        raise HTTPException(
            status_code=404,
            detail="Evaluation metrics file not found. Run ml/evaluate_model.py to generate it.",
        )
    return data
