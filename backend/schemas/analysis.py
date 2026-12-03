"""Pydantic request and response schemas for TruthFrame AI."""

from typing import Any, Literal
from pydantic import BaseModel, Field


VerdictType = Literal["REAL", "FAKE", "INCONCLUSIVE"]


class VideoMetadata(BaseModel):
    """Technical metadata extracted from the uploaded video stream."""

    filename: str
    file_size_bytes: int
    file_size_mb: float
    container_format: str
    sha256_hash: str
    duration_seconds: float
    fps: float
    width: int
    height: int
    resolution: str
    total_frames: int
    sampled_frame_count: int
    sampled_frame_indices: list[int]


class FrameQualityMetrics(BaseModel):
    """Technical visual quality measurements for a single sampled frame."""

    brightness_mean: float = Field(..., description="Mean grayscale luminance (0-255)")
    contrast_std: float = Field(..., description="Grayscale luminance standard deviation")
    sharpness_laplacian: float = Field(..., description="Variance of Laplacian focus/sharpness indicator")
    quality_label: Literal["Sharp", "Moderate", "Soft / Blurry"]
    brightness_delta_prev: float | None = None
    sharpness_delta_prev: float | None = None
    readable: bool = True


class SampledFrameInfo(BaseModel):
    """Sampled video frame preview, quality telemetry, and optional Grad-CAM overlay."""

    sequence_index: int
    frame_number: int
    timestamp: float
    image: str
    gradcam_image: str | None = None
    gradcam_peak_region: str | None = None
    gradcam_intensity: float | None = None
    quality: FrameQualityMetrics


class TemporalQualitySummary(BaseModel):
    """Aggregate temporal video quality observations across the sampled frames."""

    readable_frames: int
    unreadable_frames: int
    mean_brightness: float
    brightness_std: float
    mean_sharpness: float
    min_sharpness: float
    max_sharpness: float
    sharpness_variation_ratio: float
    quality_consistency: Literal["Consistent", "Moderate Variation", "High Variation"]
    observations: list[str]
    disclaimer: str


class UncertaintyInfo(BaseModel):
    """Prediction uncertainty, experimental calibration, and threshold disclosure."""

    raw_fake_probability: float
    calibrated_fake_probability: float
    calibration_method: str
    calibration_note: str
    decision_threshold: float
    inconclusive_low: float
    inconclusive_high: float
    is_inconclusive: bool
    margin_from_boundary: float
    uncertainty_level: Literal["High Uncertainty", "Moderate Uncertainty", "Lower Uncertainty"]
    interpretation: str
    limitations: list[str]


class ExplainabilitySummary(BaseModel):
    """Grad-CAM explainability status, methodology, and technical limitations."""

    method: str
    available: bool
    target_layer: str
    spatial_grid: str
    explanation: str
    limitations: list[str]


class ForensicLedger(BaseModel):
    """Traceable forensic record linking file hash, model version, and sample indices."""

    analysis_id: str
    report_id: str
    analyzed_at: str
    sha256_hash: str
    model_name: str
    model_version: str
    model_architecture: str
    sampled_indices: list[int]
    sampled_timestamps: list[float]
    report_status: str


class AnalysisResponse(BaseModel):
    """Complete analysis payload returned by /analyze and /api/analyze."""

    analysis_id: str
    report_id: str
    analyzed_at: str
    filename: str
    prediction: VerdictType
    raw_prediction: Literal["REAL", "FAKE"]
    fake_score: float
    real_score: float
    confidence: float
    message: str
    warnings: list[str]
    metadata: VideoMetadata
    sampled_frames: list[SampledFrameInfo]
    temporal_quality: TemporalQualitySummary
    uncertainty: UncertaintyInfo
    explainability: ExplainabilitySummary
    ledger: ForensicLedger


class HistoryListItem(BaseModel):
    """Summary row for persisted analysis history records."""

    analysis_id: str
    report_id: str
    filename: str
    sha256_hash: str
    prediction: VerdictType
    raw_prediction: Literal["REAL", "FAKE"]
    real_score: float
    fake_score: float
    confidence: float
    model_version: str
    analyzed_at: str
    report_status: str
    duration_seconds: float
    resolution: str
    fps: float
    file_size_bytes: int


class HistoryStats(BaseModel):
    """Aggregate statistics across persisted analyses."""

    total_analyses: int
    real_count: int
    fake_count: int
    inconclusive_count: int
    average_confidence: float


class HistoryListResponse(BaseModel):
    """Paginated/filtered history response."""

    items: list[HistoryListItem]
    total: int
    stats: HistoryStats


class DeleteResponse(BaseModel):
    """Response for deleting a single analysis record."""

    deleted: bool
    analysis_id: str
    message: str


class ClearHistoryResponse(BaseModel):
    """Response for clearing all persisted analysis records."""

    cleared_count: int
    message: str


class HealthResponse(BaseModel):
    """Service readiness and health status."""

    status: str
    project: str
    version: str
    model_loaded: bool
    database_ready: bool
    evaluation_loaded: bool


class SystemInfoResponse(BaseModel):
    """Technical system environment and model specification."""

    project: str
    version: str
    model_name: str
    model_version: str
    model_architecture: str
    input_shape: list[int]
    num_frames: int
    max_file_size_mb: int
    allowed_extensions: list[str]
    gradcam_supported: bool
    gradcam_target_layer: str
    database_engine: str
    dataset_summary: dict[str, Any]
    limitations: list[str]
