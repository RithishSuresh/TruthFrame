"""Analysis history CRUD endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from backend.db.database import (
    clear_analyses,
    delete_analysis,
    get_analysis,
    list_analyses,
)
from backend.schemas.analysis import (
    AnalysisResponse,
    ClearHistoryResponse,
    DeleteResponse,
    HistoryListResponse,
)

router = APIRouter(prefix="/api/history", tags=["Analysis History"])


@router.get("", response_model=HistoryListResponse)
def get_history(
    request: Request,
    search: str | None = Query(default=None, max_length=128),
    prediction: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> HistoryListResponse:
    """List persisted analysis records with optional search and verdict filter."""
    if prediction and prediction.upper() not in {"ALL", "REAL", "FAKE", "INCONCLUSIVE"}:
        raise HTTPException(
            status_code=400,
            detail="Invalid prediction filter. Use REAL, FAKE, INCONCLUSIVE, or ALL.",
        )
    normalized_pred = None if not prediction or prediction.upper() == "ALL" else prediction.upper()
    return list_analyses(
        search=search,
        prediction=normalized_pred,
        limit=limit,
        offset=offset,
        db_path=request.app.state.db_path,
    )


@router.get("/{analysis_id}", response_model=AnalysisResponse)
def get_history_detail(request: Request, analysis_id: str) -> AnalysisResponse:
    """Retrieve a complete stored analysis record by analysis ID or report ID."""
    record = get_analysis(analysis_id, db_path=request.app.state.db_path)
    if record is None:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return record


@router.delete("/{analysis_id}", response_model=DeleteResponse)
def delete_history_item(request: Request, analysis_id: str) -> DeleteResponse:
    """Delete a single analysis record from SQLite."""
    deleted = delete_analysis(analysis_id, db_path=request.app.state.db_path)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    return DeleteResponse(
        deleted=True,
        analysis_id=analysis_id,
        message="Analysis record deleted.",
    )


@router.delete("", response_model=ClearHistoryResponse)
def clear_history(
    request: Request,
    confirm: bool = Query(default=False),
) -> ClearHistoryResponse:
    """Clear all stored analysis records when explicitly confirmed."""
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Confirmation query parameter 'confirm=true' is required to clear history.",
        )
    count = clear_analyses(db_path=request.app.state.db_path)
    return ClearHistoryResponse(
        cleared_count=count,
        message=f"Cleared {count} analysis record(s).",
    )
