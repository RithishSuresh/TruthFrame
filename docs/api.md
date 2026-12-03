# TruthFrame AI — REST API Reference

Base URL (local development): `http://127.0.0.1:8000`
Interactive Swagger UI: `http://127.0.0.1:8000/docs`

## Endpoints

### 1. Health & System Information

- `GET /`
  - Legacy root status check (`project`, `status`, `version`, `model_loaded`).
- `GET /api/health`
  - Readiness probe returning `status` (`healthy` | `degraded`), `model_loaded`, `database_ready`, and `evaluation_loaded`.
- `GET /api/system`
  - Returns model architecture, input shape `[10, 224, 224, 3]`, max upload size (`100 MB`), supported extensions, Grad-CAM target layer (`mobilenetv2_1.00_224/out_relu`), SQLite status, dataset summary, and system limitations.

### 2. Video Analysis

- `POST /api/analyze` (alias `POST /analyze` preserved for backwards compatibility)
  - **Content-Type:** `multipart/form-data` with field `file` (`.mp4`, `.avi`, `.mov`, `.mkv`, max `100 MB`).
  - **Validations & Error Codes:**
    - `400 Bad Request`: Unsupported extension, empty file (`0` bytes), or corrupted/unreadable video stream.
    - `413 Payload Too Large`: File exceeds `100 MB`.
    - `503 Service Unavailable`: Model not loaded.
  - **Response (`200 OK`):** JSON `AnalysisResponse` containing:
    - `analysis_id`, `report_id`, `analyzed_at`, `filename`
    - `prediction` (`REAL` | `FAKE` | `INCONCLUSIVE`), `raw_prediction` (`REAL` | `FAKE`), `fake_score`, `real_score`, `confidence`
    - `metadata`: duration, FPS, width, height, resolution, total frames, SHA-256 digest, sampled indices
    - `sampled_frames`: 10 chronological frame records (`sequence_index`, `frame_number`, `timestamp`, `image`, `gradcam_image`, `gradcam_peak_region`, `gradcam_intensity`, `quality`)
    - `temporal_quality`: summary metrics (`mean_brightness`, `mean_sharpness`, `quality_consistency`, `observations`, `disclaimer`)
    - `uncertainty`: raw/calibrated scores, threshold band `[0.42, 0.58]`, `uncertainty_level`, `interpretation`, `limitations`
    - `explainability`: method, target layer, spatial grid, explanation, limitations
    - `ledger`: reproducible forensic record

### 3. Analysis History (SQLite Persistence)

- `GET /api/history`
  - Query parameters: `search` (matches filename, SHA-256, Report ID, Analysis ID), `prediction` (`ALL` | `REAL` | `FAKE` | `INCONCLUSIVE`), `limit` (1–200), `offset`.
  - Returns `items`, `total`, and aggregate `stats`.
- `GET /api/history/{analysis_id}`
  - Returns full `AnalysisResponse` by `analysis_id` or `report_id` (`404` if missing).
- `DELETE /api/history/{analysis_id}`
  - Deletes a single analysis record (`404` if missing).
- `DELETE /api/history?confirm=true`
  - Clears all analysis records. Requires `confirm=true` (`400` otherwise).

### 4. Forensic PDF Reports

- `GET /api/reports/{analysis_id}/pdf`
  - Generates and returns a downloadable `application/pdf` forensic report (`TruthFrame_<report_id>.pdf`) and updates `report_status` to `"PDF Exported"`.

### 5. Model Evaluation

- `GET /api/evaluation`
  - Returns `models/evaluation_metrics.json` containing genuine metrics computed on the validation (`n=16`) and held-out test (`n=16`) splits, confusion matrices, ROC curves, validation-only threshold sweeps, and dataset limitations.
