"""FastAPI endpoint integration tests using mocked model inference and isolated SQLite DB."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.schemas.analysis import ExplainabilitySummary
from backend.services.model_service import GradCAMFrameResult, InferenceOutput
from backend.services import video_forensics


class MockModelService:
    """Fast deterministic substitute for TruthFrameModelService during API tests."""

    def __init__(self, fake_prob: float = 0.78) -> None:
        self.fake_prob = fake_prob
        self.is_loaded = True
        self.gradcam_ready = True

    def load(self) -> None:
        self.is_loaded = True

    def predict_with_explainability(self, frames_uint8: np.ndarray) -> InferenceOutput:
        import base64

        assert frames_uint8.shape == (10, 224, 224, 3)
        ok, buf = cv2.imencode(".jpg", frames_uint8[0])
        assert ok
        cam_url = f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('utf-8')}"
        cam_results = [
            GradCAMFrameResult(
                overlay_data_url=cam_url,
                peak_region="Center",
                intensity=0.45,
            )
            for _ in range(10)
        ]
        return InferenceOutput(
            raw_fake_prob=self.fake_prob,
            gradcam_results=cam_results,
            explainability=ExplainabilitySummary(
                method="Sequence-Aware Spatial-Temporal Grad-CAM",
                available=True,
                target_layer="mobilenetv2_1.00_224/out_relu (7x7x1280)",
                spatial_grid="7x7 upsampled to 224x224",
                explanation="Mock Grad-CAM output for unit testing.",
                limitations=["Coarse 7x7 spatial grid."],
            ),
        )


def _build_synthetic_mp4_bytes(frame_count: int = 12) -> bytes:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf_file:
        path = Path(tf_file.name)
    try:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (160, 120))
        assert writer.isOpened()
        for idx in range(frame_count):
            frame = np.full((120, 160, 3), 50 + idx * 10, dtype=np.uint8)
            cv2.rectangle(frame, (30, 30), (110, 90), (60, 220, 200), -1)
            writer.write(frame)
        writer.release()
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


@pytest.fixture()
def api_client(tmp_path: Path):
    db_path = tmp_path / "api_test.db"
    app = create_app(
        model_service=MockModelService(fake_prob=0.81),  # type: ignore[arg-type]
        db_path=db_path,
        load_model_on_startup=False,
    )
    with TestClient(app) as client:
        yield client, app


def test_home_health_and_system_endpoints(api_client):
    client, _ = api_client

    home = client.get("/")
    assert home.status_code == 200
    assert home.json()["project"] == "TruthFrame AI"
    assert home.json()["model_loaded"] is True

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"
    assert health.json()["database_ready"] is True

    sys_info = client.get("/api/system")
    assert sys_info.status_code == 200
    assert sys_info.json()["num_frames"] == 10
    assert sys_info.json()["gradcam_supported"] is True


def test_invalid_empty_corrupted_and_oversized_uploads(api_client, monkeypatch):
    client, _ = api_client

    # Invalid format
    r_ext = client.post(
        "/api/analyze",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert r_ext.status_code == 400

    # Empty upload
    r_empty = client.post(
        "/api/analyze",
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
    )
    assert r_empty.status_code == 400

    # Corrupted mp4 bytes
    r_corrupt = client.post(
        "/api/analyze",
        files={"file": ("corrupt.mp4", io.BytesIO(b"not_a_real_video"), "video/mp4")},
    )
    assert r_corrupt.status_code == 400

    # Oversized upload (temporarily tighten limit to 1 KB for test speed)
    monkeypatch.setattr(video_forensics, "MAX_FILE_SIZE", 1024)
    r_big = client.post(
        "/api/analyze",
        files={"file": ("big.mp4", io.BytesIO(b"x" * 2048), "video/mp4")},
    )
    assert r_big.status_code == 413


def test_analyze_history_and_pdf_report_flow(api_client):
    client, app = api_client
    video_bytes = _build_synthetic_mp4_bytes()

    # 1. Analyze via /api/analyze (FAKE prediction 81%)
    res = client.post(
        "/api/analyze",
        files={"file": ("sample_clip.mp4", io.BytesIO(video_bytes), "video/mp4")},
    )
    assert res.status_code == 200, res.text
    payload = res.json()
    assert payload["filename"] == "sample_clip.mp4"
    assert payload["prediction"] == "FAKE"
    assert payload["fake_score"] == 81.0
    assert payload["real_score"] == 19.0
    assert len(payload["sampled_frames"]) == 10
    assert payload["explainability"]["available"] is True
    assert len(payload["metadata"]["sha256_hash"]) == 64

    analysis_id = payload["analysis_id"]

    # 2. Legacy /analyze route also works (test INCONCLUSIVE band)
    app.state.model_service.fake_prob = 0.49
    res_inc = client.post(
        "/analyze",
        files={"file": ("ambiguous.mp4", io.BytesIO(video_bytes), "video/mp4")},
    )
    assert res_inc.status_code == 200
    assert res_inc.json()["prediction"] == "INCONCLUSIVE"
    assert res_inc.json()["uncertainty"]["is_inconclusive"] is True

    # 3. History list, filter, detail
    hist = client.get("/api/history?prediction=FAKE")
    assert hist.status_code == 200
    assert hist.json()["total"] == 1
    assert hist.json()["stats"]["total_analyses"] == 2

    detail = client.get(f"/api/history/{analysis_id}")
    assert detail.status_code == 200
    assert detail.json()["analysis_id"] == analysis_id

    # 4. PDF report generation
    pdf_res = client.get(f"/api/reports/{analysis_id}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content.startswith(b"%PDF-")

    # 5. Delete single and clear history confirmation guard
    del_res = client.delete(f"/api/history/{analysis_id}")
    assert del_res.status_code == 200
    assert client.get(f"/api/history/{analysis_id}").status_code == 404

    clear_no_confirm = client.delete("/api/history")
    assert clear_no_confirm.status_code == 400

    clear_ok = client.delete("/api/history?confirm=true")
    assert clear_ok.status_code == 200
    assert clear_ok.json()["cleared_count"] == 1


def test_evaluation_endpoint_returns_genuine_metrics(api_client):
    client, _ = api_client
    res = client.get("/api/evaluation")
    assert res.status_code == 200
    data = res.json()
    assert data["test_metrics"]["sample_count"] == 16
    assert data["validation_metrics"]["sample_count"] == 16
    assert data["test_metrics"]["accuracy"] == 0.5
