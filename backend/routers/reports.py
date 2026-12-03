"""Forensic PDF report download endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

from backend.db.database import get_analysis, mark_report_generated
from backend.services.evaluation_service import load_evaluation_metrics
from backend.services.report_service import generate_forensic_pdf

router = APIRouter(prefix="/api/reports", tags=["Forensic Reports"])


@router.get("/{analysis_id}/pdf")
def download_forensic_report(request: Request, analysis_id: str) -> Response:
    """Generate and return a downloadable PDF forensic report for an analysis."""
    db_path = request.app.state.db_path
    analysis = get_analysis(analysis_id, db_path=db_path)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    eval_data = load_evaluation_metrics(request.app.state.evaluation_path)
    pdf_bytes = generate_forensic_pdf(analysis, evaluation_context=eval_data)
    mark_report_generated(analysis.analysis_id, db_path=db_path)

    safe_report_id = "".join(
        ch for ch in analysis.report_id if ch.isalnum() or ch in {"-", "_"}
    )
    filename = f"TruthFrame_{safe_report_id or 'Report'}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
