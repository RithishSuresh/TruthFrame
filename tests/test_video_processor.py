"""Tests for video metadata extraction in ml.video_processor."""

from pathlib import Path
import cv2
import numpy as np
import pytest

from ml.video_processor import get_video_info


def test_get_video_info_reads_synthetic_video(tmp_path: Path):
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (128, 96))
    for _ in range(10):
        writer.write(np.zeros((96, 128, 3), dtype=np.uint8))
    writer.release()

    info = get_video_info(str(video_path))
    assert info["width"] == 128
    assert info["height"] == 96
    assert info["total_frames"] == 10
    assert info["fps"] == 25.0


def test_get_video_info_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        get_video_info(str(tmp_path / "missing.mp4"))
