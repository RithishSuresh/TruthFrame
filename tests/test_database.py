"""Tests for SQLite forensic analysis history persistence."""

from pathlib import Path

from backend.db.database import (
    clear_analyses,
    delete_analysis,
    get_analysis,
    init_db,
    list_analyses,
    mark_report_generated,
    save_analysis,
)
from backend.schemas.analysis import (
    AnalysisResponse,
    ExplainabilitySummary,
    ForensicLedger,
    FrameQualityMetrics,
    SampledFrameInfo,
    TemporalQualitySummary,
    UncertaintyInfo,
    VideoMetadata,
)


def _sample_record(
    analysis_id: str,
    report_id: str,
    filename: str,
    prediction: str,
    fake_score: float,
    sha256_hash: str,
) -> AnalysisResponse:
    real_score = round(100.0 - fake_score, 2)
    confidence = max(fake_score, real_score)
    raw_pred = "FAKE" if fake_score >= 50.0 else "REAL"
    return AnalysisResponse(
        analysis_id=analysis_id,
        report_id=report_id,
        analyzed_at="2026-12-03T10:00:00Z",
        filename=filename,
        prediction=prediction,  # type: ignore[arg-type]
        raw_prediction=raw_pred,  # type: ignore[arg-type]
        fake_score=fake_score,
        real_score=real_score,
        confidence=confidence,
        message="Screening result only.",
        warnings=[],
        metadata=VideoMetadata(
            filename=filename,
            file_size_bytes=12345,
            file_size_mb=0.012,
            container_format="MP4",
            sha256_hash=sha256_hash,
            duration_seconds=2.5,
            fps=30.0,
            width=640,
            height=480,
            resolution="640x480",
            total_frames=75,
            sampled_frame_count=1,
            sampled_frame_indices=[0],
        ),
        sampled_frames=[
            SampledFrameInfo(
                sequence_index=1,
                frame_number=0,
                timestamp=0.0,
                image="data:image/jpeg;base64,AAAA",
                quality=FrameQualityMetrics(
                    brightness_mean=120.0,
                    contrast_std=25.0,
                    sharpness_laplacian=150.0,
                    quality_label="Sharp",
                ),
            )
        ],
        temporal_quality=TemporalQualitySummary(
            readable_frames=1,
            unreadable_frames=0,
            mean_brightness=120.0,
            brightness_std=0.0,
            mean_sharpness=150.0,
            min_sharpness=150.0,
            max_sharpness=150.0,
            sharpness_variation_ratio=0.0,
            quality_consistency="Consistent",
            observations=["All frames decoded cleanly."],
            disclaimer="Quality metrics do not prove manipulation.",
        ),
        uncertainty=UncertaintyInfo(
            raw_fake_probability=fake_score / 100.0,
            calibrated_fake_probability=fake_score / 100.0,
            calibration_method="Experimental Platt Scaling",
            calibration_note="Experimental only.",
            decision_threshold=0.5,
            inconclusive_low=0.42,
            inconclusive_high=0.58,
            is_inconclusive=(prediction == "INCONCLUSIVE"),
            margin_from_boundary=abs(fake_score / 100.0 - 0.5),
            uncertainty_level="Moderate Uncertainty",
            interpretation="Test interpretation.",
            limitations=["Preliminary 16-video test set."],
        ),
        explainability=ExplainabilitySummary(
            method="Sequence-Aware Spatial-Temporal Grad-CAM",
            available=False,
            target_layer="out_relu",
            spatial_grid="7x7",
            explanation="Mock explainability.",
            limitations=["Coarse 7x7 grid."],
        ),
        ledger=ForensicLedger(
            analysis_id=analysis_id,
            report_id=report_id,
            analyzed_at="2026-12-03T10:00:00Z",
            sha256_hash=sha256_hash,
            model_name="TruthFrame_CNN_LSTM",
            model_version="1.0.0",
            model_architecture="MobileNetV2 + LSTM(128)",
            sampled_indices=[0],
            sampled_timestamps=[0.0],
            report_status="Ready for PDF Export",
        ),
    )


def test_sqlite_crud_search_filter_and_clear(tmp_path: Path):
    db_path = tmp_path / "test_history.db"
    init_db(db_path)

    r1 = _sample_record("TF-001", "RPT-001", "alpha.mp4", "REAL", 22.0, "a" * 64)
    r2 = _sample_record("TF-002", "RPT-002", "beta.mp4", "FAKE", 79.0, "b" * 64)
    r3 = _sample_record("TF-003", "RPT-003", "gamma.mp4", "INCONCLUSIVE", 49.5, "c" * 64)

    save_analysis(r1, db_path=db_path)
    save_analysis(r2, db_path=db_path)
    save_analysis(r3, db_path=db_path)

    all_records = list_analyses(db_path=db_path)
    assert all_records.total == 3
    assert all_records.stats.real_count == 1
    assert all_records.stats.fake_count == 1
    assert all_records.stats.inconclusive_count == 1

    filtered = list_analyses(prediction="FAKE", db_path=db_path)
    assert filtered.total == 1
    assert filtered.items[0].filename == "beta.mp4"

    searched = list_analyses(search="b" * 10, db_path=db_path)
    assert searched.total == 1
    assert searched.items[0].analysis_id == "TF-002"

    mark_report_generated("TF-001", db_path=db_path)
    fetched = get_analysis("TF-001", db_path=db_path)
    assert fetched is not None
    assert fetched.ledger.report_status == "PDF Exported"

    assert delete_analysis("TF-002", db_path=db_path) is True
    assert get_analysis("TF-002", db_path=db_path) is None
    assert delete_analysis("TF-NONEXISTENT", db_path=db_path) is False

    cleared = clear_analyses(db_path=db_path)
    assert cleared == 2
    assert list_analyses(db_path=db_path).total == 0
