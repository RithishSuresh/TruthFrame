"""Tests for video forensics extraction, uncertainty calibration, and model service."""

import hashlib
from pathlib import Path
import cv2
import numpy as np
import pytest

from backend.services.calibration_service import interpret_prediction
from backend.services.model_service import TruthFrameModelService
from backend.services.video_forensics import inspect_and_sample_video


def _write_test_video(path: Path, frames: int = 12, width: int = 240, height: int = 180) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((height, width, 3), 60 + i * 10, dtype=np.uint8)
        cv2.circle(img, (120, 90), 35, (20, 210, 190), -1)
        writer.write(img)
    writer.release()


def test_video_forensics_extracts_metadata_hash_and_quality(tmp_path: Path):
    video_path = tmp_path / "sample_forensics.mp4"
    _write_test_video(video_path)
    sha = hashlib.sha256(video_path.read_bytes()).hexdigest()

    payload = inspect_and_sample_video(
        video_path=video_path,
        filename=video_path.name,
        file_size_bytes=video_path.stat().st_size,
        sha256_hash=sha,
        extension=".mp4",
    )

    assert payload.model_frames.shape == (10, 224, 224, 3)
    assert payload.model_frames.dtype == np.uint8
    assert payload.metadata.sha256_hash == sha
    assert payload.metadata.resolution == "240x180"
    assert payload.metadata.total_frames == 12
    assert len(payload.sampled_frames) == 10
    assert payload.temporal_quality.readable_frames == 10
    assert payload.temporal_quality.unreadable_frames == 0
    assert "do NOT prove" in payload.temporal_quality.disclaimer


def test_calibration_flags_inconclusive_band():
    verdict_inc, raw_inc, info_inc = interpret_prediction(0.51, None)
    assert verdict_inc == "INCONCLUSIVE"
    assert raw_inc == "FAKE"
    assert info_inc.is_inconclusive is True

    verdict_real, _, info_real = interpret_prediction(0.20, None)
    assert verdict_real == "REAL"
    assert info_real.is_inconclusive is False

    verdict_fake, _, info_fake = interpret_prediction(0.85, None)
    assert verdict_fake == "FAKE"
    assert info_fake.is_inconclusive is False


def test_model_service_raises_when_missing_path(tmp_path: Path):
    service = TruthFrameModelService(tmp_path / "nonexistent.keras")
    assert service.is_loaded is False
    with pytest.raises(RuntimeError):
        service.load()
