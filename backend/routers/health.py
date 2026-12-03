"""Health, readiness, and system information endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.core.config import (
    ALLOWED_EXTENSIONS,
    APP_TITLE,
    APP_VERSION,
    IMAGE_SIZE,
    MAX_FILE_SIZE,
    MODEL_ARCHITECTURE,
    MODEL_NAME,
    MODEL_VERSION,
    NUM_FRAMES,
)
from backend.schemas.analysis import HealthResponse, SystemInfoResponse
from backend.services.evaluation_service import load_evaluation_metrics

router = APIRouter(tags=["System & Health"])


@router.get("/")
def home(request: Request) -> dict[str, object]:
    """Legacy root status endpoint preserved for compatibility."""
    model_service = request.app.state.model_service
    return {
        "project": APP_TITLE,
        "status": "Backend running",
        "version": APP_VERSION,
        "model_loaded": bool(model_service and model_service.is_loaded),
    }


@router.get("/api/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Service readiness endpoint reporting model, database, and evaluation status."""
    model_service = request.app.state.model_service
    eval_data = load_evaluation_metrics(request.app.state.evaluation_path)
    db_path = request.app.state.db_path
    return HealthResponse(
        status="healthy" if (model_service and model_service.is_loaded) else "degraded",
        project=APP_TITLE,
        version=APP_VERSION,
        model_loaded=bool(model_service and model_service.is_loaded),
        database_ready=db_path.exists(),
        evaluation_loaded=eval_data is not None,
    )


@router.get("/api/system", response_model=SystemInfoResponse)
def system_info(request: Request) -> SystemInfoResponse:
    """Return technical specifications, model configuration, and system limitations."""
    model_service = request.app.state.model_service
    eval_data = load_evaluation_metrics(request.app.state.evaluation_path) or {}
    dataset_summary = eval_data.get(
        "dataset",
        {
            "total_videos": 106,
            "readable_videos": 106,
            "total_pairs": 53,
            "pair_aware_splitting": True,
        },
    )
    limitations = eval_data.get(
        "limitations",
        [
            "Preliminary research prototype trained on a 106-video paired dataset (53 real, 53 fake).",
            "Measured held-out test accuracy is 50.0% on 16 test videos (ROC-AUC 0.5469).",
            "Does not store uploaded videos permanently; only metadata, thumbnails, and ledger records persist.",
        ],
    )
    return SystemInfoResponse(
        project=APP_TITLE,
        version=APP_VERSION,
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        model_architecture=MODEL_ARCHITECTURE,
        input_shape=[NUM_FRAMES, IMAGE_SIZE[0], IMAGE_SIZE[1], 3],
        num_frames=NUM_FRAMES,
        max_file_size_mb=MAX_FILE_SIZE // (1024 * 1024),
        allowed_extensions=sorted(ALLOWED_EXTENSIONS),
        gradcam_supported=bool(model_service and model_service.gradcam_ready),
        gradcam_target_layer="mobilenetv2_1.00_224/out_relu (7x7x1280)",
        database_engine="SQLite 3 (local persistent ledger)",
        dataset_summary=dataset_summary,
        limitations=limitations,
    )
