"""TensorFlow/Keras model loading, sequence inference, and sequence-aware Grad-CAM."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from backend.core.config import MODEL_PATH
from backend.core.logging_config import logger
from backend.schemas.analysis import ExplainabilitySummary

if TYPE_CHECKING:
    import tensorflow as tf


@dataclass
class GradCAMFrameResult:
    """Grad-CAM overlay data URL and coarse region descriptor for one frame."""

    overlay_data_url: str
    peak_region: str
    intensity: float


@dataclass
class InferenceOutput:
    """Raw model score paired with optional sequence-aware Grad-CAM overlays."""

    raw_fake_prob: float
    gradcam_results: list[GradCAMFrameResult]
    explainability: ExplainabilitySummary


def _describe_peak_region(cam_7x7: np.ndarray) -> str:
    if float(np.max(cam_7x7)) <= 1e-6:
        return "Minimal activation"
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam_7x7)), cam_7x7.shape)
    h, w = cam_7x7.shape
    v_pos = "Upper" if peak_y < h / 3 else ("Lower" if peak_y >= (2 * h) / 3 else "Mid")
    h_pos = "Left" if peak_x < w / 3 else ("Right" if peak_x >= (2 * w) / 3 else "Center")
    if v_pos == "Mid" and h_pos == "Center":
        return "Center"
    return f"{v_pos}-{h_pos}"


def _encode_overlay_jpg(orig_rgb: np.ndarray, cam_7x7: np.ndarray) -> str:
    h, w = orig_rgb.shape[:2]
    resized_cam = cv2.resize(cam_7x7.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    resized_cam = np.clip(resized_cam, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * resized_cam)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = np.clip(0.60 * orig_rgb.astype(np.float32) + 0.40 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    blended_bgr = cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", blended_bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise ValueError("Failed to encode Grad-CAM overlay image.")
    return f"data:image/jpeg;base64,{base64.b64encode(encoded.tobytes()).decode('utf-8')}"


class TruthFrameModelService:
    """Manages lifecycle, inference, and Grad-CAM explainability for TruthFrame CNN-LSTM."""

    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self.model: Any = None
        self._rescaling_layer = None
        self._conv_model: Any = None
        self._gap_layer = None
        self._lstm_layer = None
        self._dense_layer = None
        self.gradcam_ready = False

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        """Load the saved Keras model without recompiling or altering weights."""
        if not self.model_path.exists():
            raise RuntimeError(f"Model file not found: {self.model_path}")

        import tensorflow as tf

        self.model = tf.keras.models.load_model(self.model_path, compile=False)
        self._setup_gradcam_subgraphs()
        logger.info(
            "Loaded model %s (gradcam_ready=%s)",
            self.model_path.name,
            self.gradcam_ready,
        )

    def _setup_gradcam_subgraphs(self) -> None:
        """Extract MobileNetV2 spatial out_relu and temporal layers for Grad-CAM."""
        self.gradcam_ready = False
        if self.model is None:
            return
        try:
            import tensorflow as tf

            self._rescaling_layer = self.model.get_layer("rescaling")
            td_layer = self.model.get_layer("time_distributed")
            inner_cnn = td_layer.layer
            out_relu = inner_cnn.get_layer("out_relu")
            self._gap_layer = inner_cnn.get_layer("global_average_pooling2d")
            self._conv_model = tf.keras.Model(
                inputs=inner_cnn.input,
                outputs=out_relu.output,
            )
            self._lstm_layer = self.model.get_layer("lstm")
            self._dense_layer = self.model.get_layer("dense")
            self.gradcam_ready = True
        except Exception as exc:
            logger.warning("Grad-CAM subgraph setup unavailable: %s", exc)
            self.gradcam_ready = False

    def predict_with_explainability(self, frames_uint8: np.ndarray) -> InferenceOutput:
        """
        Run CNN-LSTM inference on shape (10, 224, 224, 3) uint8 frames and compute
        sequence-aware Grad-CAM overlays across the 10 frames when supported.
        """
        if self.model is None:
            raise RuntimeError("AI model is not loaded.")

        batch = np.expand_dims(frames_uint8, axis=0)
        raw_fake_prob = float(self.model.predict(batch, verbose=0)[0][0])

        gradcam_results: list[GradCAMFrameResult] = []
        explainability = self._default_explainability(available=False)

        if self.gradcam_ready and self._conv_model is not None:
            try:
                gradcam_results = self._compute_sequence_gradcam(frames_uint8, raw_fake_prob)
                direction = "FAKE" if raw_fake_prob >= 0.5 else "REAL"
                explainability = ExplainabilitySummary(
                    method="Sequence-Aware Spatial-Temporal Grad-CAM",
                    available=True,
                    target_layer="mobilenetv2_1.00_224/out_relu (7x7x1280)",
                    spatial_grid="7x7 upsampled to 224x224",
                    explanation=(
                        f"Heatmaps highlight spatial regions in each sampled frame whose MobileNetV2 "
                        f"activations most strongly influenced the LSTM sequence pre-sigmoid logit toward "
                        f"its {direction} leaning."
                    ),
                    limitations=[
                        "Coarse 7x7 spatial feature grid upsampled to 224x224; cannot localize fine pixel boundaries.",
                        "Gradients propagate through the LSTM across all 10 frames, reflecting sequence-level feature contribution rather than independent per-frame authenticity.",
                        "MobileNetV2 backbone uses frozen ImageNet weights; highlighted regions do not prove deepfake manipulation.",
                    ],
                )
            except Exception as exc:
                logger.warning("Grad-CAM computation failed, continuing with prediction: %s", exc)
                gradcam_results = []

        return InferenceOutput(
            raw_fake_prob=raw_fake_prob,
            gradcam_results=gradcam_results,
            explainability=explainability,
        )

    def _default_explainability(self, available: bool = False) -> ExplainabilitySummary:
        return ExplainabilitySummary(
            method="Sequence-Aware Spatial-Temporal Grad-CAM",
            available=available,
            target_layer="mobilenetv2_1.00_224/out_relu (7x7x1280)",
            spatial_grid="7x7 upsampled to 224x224",
            explanation=(
                "Explainability overlays were not generated for this run."
                if not available
                else "Heatmaps show sequence-level spatial sensitivity."
            ),
            limitations=[
                "Coarse 7x7 spatial resolution upsampled to 224x224.",
                "Sequence-level LSTM coupling means frame heatmaps do not measure single-frame authenticity.",
                "Attention maps are diagnostic aids only and never proof of manipulation.",
            ],
        )

    def _compute_sequence_gradcam(
        self,
        frames_uint8: np.ndarray,
        raw_fake_prob: float,
    ) -> list[GradCAMFrameResult]:
        assert self._rescaling_layer is not None
        assert self._conv_model is not None
        assert self._gap_layer is not None
        assert self._lstm_layer is not None
        assert self._dense_layer is not None

        import tensorflow as tf

        num_frames = frames_uint8.shape[0]
        x_tensor = tf.cast(tf.expand_dims(frames_uint8, axis=0), tf.float32)
        x_rescaled = self._rescaling_layer(x_tensor)
        frames_flat = tf.reshape(x_rescaled, (num_frames, 224, 224, 3))

        with tf.GradientTape() as tape:
            conv_maps = self._conv_model(frames_flat, training=False)
            tape.watch(conv_maps)
            pooled = self._gap_layer(conv_maps)
            seq_features = tf.reshape(pooled, (1, num_frames, 1280))
            lstm_out = self._lstm_layer(seq_features, training=False)
            # Pre-sigmoid logit avoids sigmoid saturation gradients
            logit = tf.matmul(lstm_out, self._dense_layer.kernel) + self._dense_layer.bias
            target_score = logit[0, 0] if raw_fake_prob >= 0.5 else -logit[0, 0]

        grads = tape.gradient(target_score, conv_maps)
        if grads is None:
            return []

        conv_np = conv_maps.numpy()  # (10, 7, 7, 1280)
        grads_np = grads.numpy()    # (10, 7, 7, 1280)

        results: list[GradCAMFrameResult] = []
        for idx in range(num_frames):
            weights = np.mean(grads_np[idx], axis=(0, 1))  # (1280,)
            cam = np.tensordot(conv_np[idx], weights, axes=([2], [0]))  # (7, 7)
            cam = np.maximum(cam, 0.0)
            max_val = float(np.max(cam))
            cam_norm = cam / max_val if max_val > 1e-8 else np.zeros_like(cam)

            overlay_url = _encode_overlay_jpg(frames_uint8[idx], cam_norm)
            results.append(
                GradCAMFrameResult(
                    overlay_data_url=overlay_url,
                    peak_region=_describe_peak_region(cam_norm),
                    intensity=round(float(np.mean(cam_norm)), 3),
                )
            )
        return results
