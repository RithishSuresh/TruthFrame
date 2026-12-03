"""Video upload validation, SHA-256 hashing, metadata extraction, and temporal frame inspection."""

from __future__ import annotations

import base64
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from backend.core.config import (
    ALLOWED_EXTENSIONS,
    IMAGE_SIZE,
    MAX_FILE_SIZE,
    NUM_FRAMES,
    UPLOAD_CHUNK_SIZE,
)
from backend.schemas.analysis import (
    FrameQualityMetrics,
    SampledFrameInfo,
    TemporalQualitySummary,
    VideoMetadata,
)


@dataclass
class ExtractedVideoPayload:
    """In-memory artifacts extracted from an uploaded video before model inference."""

    model_frames: np.ndarray  # shape (NUM_FRAMES, 224, 224, 3), dtype uint8
    metadata: VideoMetadata
    sampled_frames: list[SampledFrameInfo]
    temporal_quality: TemporalQualitySummary
    warnings: list[str]


def sanitize_filename(filename: str | None) -> str:
    """Return a clean basename without directory traversal components."""
    raw = (filename or "uploaded_video.mp4").strip()
    name = Path(raw).name
    return name or "uploaded_video.mp4"


def validate_video_extension(filename: str) -> str:
    """Validate file extension against supported video containers."""
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{extension or 'none'}'. Allowed formats: {allowed_str}.",
        )
    return extension


async def stream_upload_to_tempfile(file: UploadFile) -> tuple[Path, str, int, str, str]:
    """
    Stream an uploaded file to a temporary path while computing its SHA-256 digest
    and enforcing size and non-empty constraints.
    """
    clean_name = sanitize_filename(file.filename)
    extension = validate_video_extension(clean_name)

    hasher = hashlib.sha256()
    total_size = 0
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            while True:
                chunk = await file.read(UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                total_size += len(chunk)
                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB upload limit.",
                    )
                hasher.update(chunk)
                temp_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded video file is empty.",
            )

        return temp_path, clean_name, total_size, hasher.hexdigest(), extension
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def _classify_sharpness(sharpness: float) -> str:
    if sharpness >= 120.0:
        return "Sharp"
    if sharpness >= 40.0:
        return "Moderate"
    return "Soft / Blurry"


def _encode_jpeg_data_url(rgb_frame: np.ndarray, quality: int = 75) -> str:
    bgr = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Unable to encode frame preview image.")
    b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _compute_frame_quality(
    rgb_frame: np.ndarray,
    prev_brightness: float | None,
    prev_sharpness: float | None,
    readable: bool = True,
) -> FrameQualityMetrics:
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    brightness_delta = (
        round(brightness - prev_brightness, 2) if prev_brightness is not None else None
    )
    sharpness_delta = (
        round(sharpness - prev_sharpness, 2) if prev_sharpness is not None else None
    )

    return FrameQualityMetrics(
        brightness_mean=round(brightness, 2),
        contrast_std=round(contrast, 2),
        sharpness_laplacian=round(sharpness, 2),
        quality_label=_classify_sharpness(sharpness),
        brightness_delta_prev=brightness_delta,
        sharpness_delta_prev=sharpness_delta,
        readable=readable,
    )


def inspect_and_sample_video(
    video_path: Path,
    filename: str,
    file_size_bytes: int,
    sha256_hash: str,
    extension: str,
    num_frames: int = NUM_FRAMES,
) -> ExtractedVideoPayload:
    """
    Extract technical video metadata, sample evenly spaced frames for the CNN-LSTM,
    and run temporal visual quality inspection across sampled frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open the uploaded video file. It may be corrupted or use an unsupported codec.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames <= 0:
            raise ValueError("The uploaded video contains no readable frames.")
        if fps <= 0:
            raise ValueError("Unable to determine a valid frame rate (FPS) from the video.")

        duration_seconds = round(total_frames / fps, 2)
        frame_indices = [
            int(idx) for idx in np.linspace(0, total_frames - 1, num_frames, dtype=int)
        ]

        decoded_frames: list[np.ndarray | None] = []
        unreadable_indices: list[int] = []

        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()
            if not success or frame is None:
                decoded_frames.append(None)
                unreadable_indices.append(frame_index)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, IMAGE_SIZE)
            decoded_frames.append(resized)
    finally:
        cap.release()

    valid_frames = [f for f in decoded_frames if f is not None]
    if not valid_frames:
        raise ValueError("Unable to decode any sampled frames from the uploaded video.")

    warnings: list[str] = []
    if unreadable_indices:
        warnings.append(
            f"{len(unreadable_indices)} sampled frame(s) could not be decoded (indices: {unreadable_indices}); nearest readable frame was substituted to preserve 10-frame model input."
        )

    if total_frames < num_frames:
        warnings.append(
            f"Video has only {total_frames} total frames (< {num_frames}); some sampled indices repeat."
        )
    if duration_seconds < 1.0:
        warnings.append(
            f"Short video duration ({duration_seconds:.2f}s) provides limited temporal variation for sequence analysis."
        )

    model_frames_list: list[np.ndarray] = []
    sampled_frames_info: list[SampledFrameInfo] = []
    prev_brightness: float | None = None
    prev_sharpness: float | None = None
    last_valid = valid_frames[0]

    for seq_idx, (frame_index, maybe_frame) in enumerate(zip(frame_indices, decoded_frames)):
        is_readable = maybe_frame is not None
        frame_rgb = maybe_frame if maybe_frame is not None else last_valid
        if is_readable:
            last_valid = frame_rgb

        model_frames_list.append(frame_rgb)
        quality = _compute_frame_quality(
            frame_rgb,
            prev_brightness=prev_brightness,
            prev_sharpness=prev_sharpness,
            readable=is_readable,
        )
        prev_brightness = quality.brightness_mean
        prev_sharpness = quality.sharpness_laplacian

        sampled_frames_info.append(
            SampledFrameInfo(
                sequence_index=seq_idx + 1,
                frame_number=int(frame_index),
                timestamp=round(frame_index / fps, 2),
                image=_encode_jpeg_data_url(frame_rgb),
                quality=quality,
            )
        )

    brightness_vals = [f.quality.brightness_mean for f in sampled_frames_info]
    sharpness_vals = [f.quality.sharpness_laplacian for f in sampled_frames_info]

    mean_brightness = round(float(np.mean(brightness_vals)), 2)
    brightness_std = round(float(np.std(brightness_vals)), 2)
    mean_sharpness = round(float(np.mean(sharpness_vals)), 2)
    min_sharpness = round(float(np.min(sharpness_vals)), 2)
    max_sharpness = round(float(np.max(sharpness_vals)), 2)
    sharpness_variation_ratio = round(
        (max_sharpness - min_sharpness) / max(mean_sharpness, 1e-6), 2
    )

    if sharpness_variation_ratio >= 1.2 or brightness_std >= 25.0:
        consistency = "High Variation"
    elif sharpness_variation_ratio >= 0.5 or brightness_std >= 12.0:
        consistency = "Moderate Variation"
    else:
        consistency = "Consistent"

    observations: list[str] = [
        f"Mean frame luminance is {mean_brightness:.1f}/255 (std dev {brightness_std:.1f}).",
        f"Laplacian sharpness ranges from {min_sharpness:.1f} to {max_sharpness:.1f} (mean {mean_sharpness:.1f}).",
    ]
    if unreadable_indices:
        observations.append(
            f"{len(unreadable_indices)} of {num_frames} sampled frames were unreadable during seeking."
        )
    else:
        observations.append(f"All {num_frames} sampled frames decoded cleanly.")

    if consistency == "High Variation":
        observations.append(
            "Noticeable brightness or sharpness fluctuation across sampled frames (often caused by camera motion, lighting shifts, or re-encoding)."
        )
    elif mean_sharpness < 40.0:
        observations.append(
            "Overall frame sharpness is soft, which may reduce fine facial texture cues available to the CNN."
        )

    temporal_quality = TemporalQualitySummary(
        readable_frames=num_frames - len(unreadable_indices),
        unreadable_frames=len(unreadable_indices),
        mean_brightness=mean_brightness,
        brightness_std=brightness_std,
        mean_sharpness=mean_sharpness,
        min_sharpness=min_sharpness,
        max_sharpness=max_sharpness,
        sharpness_variation_ratio=sharpness_variation_ratio,
        quality_consistency=consistency,
        observations=observations,
        disclaimer=(
            "Technical video quality metrics (brightness, contrast, and Laplacian sharpness) "
            "reflect lighting, focus, and compression characteristics only. They do NOT prove "
            "or disprove deepfake manipulation."
        ),
    )

    metadata = VideoMetadata(
        filename=filename,
        file_size_bytes=file_size_bytes,
        file_size_mb=round(file_size_bytes / (1024 * 1024), 3),
        container_format=extension.lstrip(".").upper(),
        sha256_hash=sha256_hash,
        duration_seconds=duration_seconds,
        fps=round(fps, 2),
        width=width,
        height=height,
        resolution=f"{width}x{height}",
        total_frames=total_frames,
        sampled_frame_count=num_frames,
        sampled_frame_indices=frame_indices,
    )

    return ExtractedVideoPayload(
        model_frames=np.array(model_frames_list, dtype=np.uint8),
        metadata=metadata,
        sampled_frames=sampled_frames_info,
        temporal_quality=temporal_quality,
        warnings=warnings,
    )
