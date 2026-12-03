"""Tests for the ML video preprocessing pipeline using synthetic video files."""

from pathlib import Path
import cv2
import numpy as np

from ml.pipeline import process_video


def _create_synthetic_mp4(path: Path, frame_count: int = 15, fps: float = 15.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    assert writer.isOpened()
    for i in range(frame_count):
        frame = np.full((120, 160, 3), (i * 15) % 255, dtype=np.uint8)
        cv2.rectangle(frame, (20 + i, 20), (80 + i, 80), (40, 200, 180), -1)
        writer.write(frame)
    writer.release()


def test_ml_pipeline_processes_synthetic_video(tmp_path: Path):
    video_path = tmp_path / "synthetic.mp4"
    _create_synthetic_mp4(video_path)
    out_dir = tmp_path / "out"

    result = process_video(str(video_path), str(out_dir), num_frames=10)
    assert result["extracted_frames"] == 10
    assert result["processed_frames"].shape == (10, 224, 224, 3)
    assert result["video_info"]["total_frames"] == 15
