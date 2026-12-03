"""Video analysis endpoints (/analyze and /api/analyze)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.core.config import MODEL_ARCHITECTURE, MODEL_NAME, MODEL_VERSION
from backend.core.logging_config import logger
from backend.db.database import save_analysis
from backend.schemas.analysis import AnalysisResponse, ForensicLedger
from backend.services.calibration_service import interpret_prediction
from backend.services.evaluation_service import load_evaluation_metrics
from backend.services.video_forensics import (
    inspect_and_sample_video,
    stream_upload_to_tempfile,
)

router = APIRouter(tags=["Video Analysis"])


async def _run_video_analysis(request: Request, file: UploadFile) -> AnalysisResponse:
    model_service = request.app.state.model_service
    if model_service is None or not model_service.is_loaded:
        raise HTTPException(status_code=503, detail="AI model is not loaded.")

    temp_path: Path | None = None
    try:
        temp_path, clean_name, file_size, sha256_hash, extension = (
            await stream_upload_to_tempfile(file)
        )

        extracted = inspect_and_sample_video(
            video_path=temp_path,
            filename=clean_name,
            file_size_bytes=file_size,
            sha256_hash=sha256_hash,
            extension=extension,
        )

        inference_out = model_service.predict_with_explainability(extracted.model_frames)
        raw_fake_prob = float(inference_out.raw_fake_prob)
        raw_real_prob = 1.0 - raw_fake_prob

        if inference_out.gradcam_results:
            for frame_info, cam_res in zip(
                extracted.sampled_frames, inference_out.gradcam_results
            ):
                frame_info.gradcam_image = cam_res.overlay_data_url
                frame_info.gradcam_peak_region = cam_res.peak_region
                frame_info.gradcam_intensity = cam_res.intensity

        eval_data = load_evaluation_metrics(request.app.state.evaluation_path)
        verdict, raw_prediction, uncertainty = interpret_prediction(
            raw_fake_prob, eval_data
        )

        confidence = max(raw_fake_prob, raw_real_prob) * 100.0
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        analysis_id = f"TF-{uuid4().hex[:10].upper()}"
        report_id = (
            f"RPT-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid4().hex[:6].upper()}"
        )

        ledger = ForensicLedger(
            analysis_id=analysis_id,
            report_id=report_id,
            analyzed_at=now_iso,
            sha256_hash=sha256_hash,
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            model_architecture=MODEL_ARCHITECTURE,
            sampled_indices=extracted.metadata.sampled_frame_indices,
            sampled_timestamps=[f.timestamp for f in extracted.sampled_frames],
            report_status="Ready for PDF Export",
        )

        response = AnalysisResponse(
            analysis_id=analysis_id,
            report_id=report_id,
            analyzed_at=now_iso,
            filename=clean_name,
            prediction=verdict,
            raw_prediction=raw_prediction,
            fake_score=round(raw_fake_prob * 100.0, 2),
            real_score=round(raw_real_prob * 100.0, 2),
            confidence=round(confidence, 2),
            message=(
                "AI screening result only; not proof of video authenticity. "
                "Sampled frames represent sequence inputs, not individual frame verdicts."
            ),
            warnings=extracted.warnings,
            metadata=extracted.metadata,
            sampled_frames=extracted.sampled_frames,
            temporal_quality=extracted.temporal_quality,
            uncertainty=uncertainty,
            explainability=inference_out.explainability,
            ledger=ledger,
        )

        save_analysis(response, db_path=request.app.state.db_path)
        logger.info(
            "Completed analysis %s (%s) -> %s (fake=%.2f%%)",
            analysis_id,
            clean_name,
            verdict,
            response.fake_score,
        )
        return response

    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error during video analysis: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="Video analysis failed due to an internal processing error.",
        ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        await file.close()


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_video_legacy(
    request: Request, file: UploadFile = File(...)
) -> AnalysisResponse:
    """Analyze an uploaded video (legacy route preserved)."""
    return await _run_video_analysis(request, file)


@router.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_video_api(
    request: Request, file: UploadFile = File(...)
) -> AnalysisResponse:
    """Analyze an uploaded video and persist the forensic screening record."""
    return await _run_video_analysis(request, file)
