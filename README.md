# TruthFrame AI

**Explainable Temporal Deepfake Detection and Digital Video Forensics Platform**

TruthFrame AI is a full-stack digital video forensics screening platform built with **FastAPI**, **TensorFlow/Keras (MobileNetV2 + LSTM)**, **OpenCV**, **SQLite**, **ReportLab**, and **React + TypeScript + Vite**. Rather than presenting an opaque binary prediction button, TruthFrame AI centers on a **Forensic Evidence and Traceability Engine** that pairs deep learning sequence scores with cryptographic file hashing, temporal visual quality telemetry, sequence-aware Grad-CAM attribution, validation-derived uncertainty disclosures, persistent analysis records, and downloadable PDF forensic reports.

> **Important Scientific & Academic Disclosure**
> - **Preliminary Benchmark Only:** On the held-out `16`-video test split (`8 REAL / 8 FAKE`), the preserved model achieves **50.0% accuracy** and **0.5469 ROC-AUC** at threshold `0.50`.
> - **Experimental Calibration:** The `INCONCLUSIVE` band `[0.42, 0.58]` and Platt scaling parameters were investigated strictly on the `16`-video validation split and are **strictly experimental**.
> - **Not Proof of Authenticity:** AI predictions, confidence scores, SHA-256 digests, visual quality metrics, and Grad-CAM heatmaps are screening and traceability aids only. They do **not** prove whether a video is genuine or fabricated.

---

## Table of Contents
1. [Problem Statement & Objectives](#problem-statement--objectives)
2. [Proposed Solution & Core Capabilities](#proposed-solution--core-capabilities)
3. [System Architecture & Diagrams](#system-architecture--diagrams)
4. [Dataset & Pair-Aware Splitting](#dataset--pair-aware-splitting)
5. [CNN-LSTM Model & Explainability](#cnn-lstm-model--explainability)
6. [Actual Evaluation Results](#actual-evaluation-results)
7. [Installation & Execution](#installation--execution)
8. [API Documentation](#api-documentation)
9. [Project Structure & Screenshots Guide](#project-structure--screenshots-guide)
10. [Limitations & Future Scope](#limitations--future-scope)

---

## Problem Statement & Objectives

Synthetic face-swap and manipulated video media create growing verification challenges, while typical student and prototype deepfake detectors suffer from three weaknesses:
1. They output a bare `REAL`/`FAKE` label with no traceability or uncertainty communication.
2. They often suffer from data leakage when related real/fake video pairs appear across train and test splits.
3. They lack quality inspection, explainability caveats, persistent audit trails, and academic reporting outputs.

**TruthFrame AI Objectives:**
- Preserve an interpretable **MobileNetV2 + LSTM** temporal video screening pipeline.
- Prevent dataset pair leakage via `pair_id` group-aware partitioning (`37 / 8 / 8` pairs).
- Build a **Forensic Evidence Ledger** tying each screening to a unique Report ID, UTC timestamp, SHA-256 hash, technical metadata, and sampled frame indices.
- Provide **Temporal Video Quality Inspection** (brightness, contrast, Laplacian sharpness, frame readability) clearly separated from manipulation claims.
- Implement **Sequence-Aware Grad-CAM** where mathematically valid, paired with transparent technical limitations.
- Persist screening records in **SQLite** (without retaining uploaded video binaries) and export academic-grade **PDF Forensic Reports**.

---

## Proposed Solution & Core Capabilities

- **Dark Forensic Dashboard (7 Views):** Overview, New Analysis, Analysis History, Forensic Reports, Model Evaluation, Methodology, and System Information.
- **Forensic Evidence Ledger:** Streams uploads while computing a SHA-256 digest, extracts OpenCV metadata (resolution, FPS, duration, total frames, container), and assigns unique `TF-*` and `RPT-*` identifiers.
- **Temporal Quality Timeline:** Plots brightness and Laplacian sharpness across the 10 sampled frames and flags unreadable frames or high quality variation.
- **Sequence-Aware Grad-CAM:** Computes gradients from the pre-sigmoid dense logit through `LSTM(128)` and `GlobalAveragePooling2D` back to `mobilenetv2_1.00_224/out_relu` (`7×7×1280`), offering Original, Grad-CAM, and Side-by-Side views.
- **Reliability-Aware Verdicts (`REAL` / `FAKE` / `INCONCLUSIVE`):** Uses an experimental validation-derived uncertainty band `[0.42, 0.58]` and explicitly distinguishes prediction score from verified accuracy.
- **Downloadable PDF Dossiers:** Generates multi-page ReportLab forensic screening reports (`TruthFrame_<report_id>.pdf`).

---

## System Architecture & Diagrams

Full Mermaid diagrams for **System Architecture**, **Data Flow**, **ML Pipeline**, and **SQLite Database Schema** are documented in [docs/architecture.md](docs/architecture.md).

```mermaid
flowchart LR
    FE["React + TypeScript Forensic Dashboard"] -->|REST + Multipart| API["FastAPI Backend"]
    API --> VF["Upload Validator, SHA-256 & Quality Inspector"]
    VF --> ML["CNN-LSTM + Sequence-Aware Grad-CAM"]
    ML --> CAL["Experimental Calibration & Uncertainty Engine"]
    CAL --> DB["SQLite 3 Ledger"]
    DB --> PDF["ReportLab PDF Exporter"]
```

---

## Dataset & Pair-Aware Splitting

- **Corpus:** 106 readable `.mp4` videos (`53 REAL` `v1..v53`, `53 FAKE` `vs1..vs53`) verified in `dataset/metadata/audit_report.csv`.
- **Pair-Aware Splitting (`ml/create_splits.py`):** Matched real/fake pairs share a `pair_id` (`1..53`) and are partitioned at the pair level to prevent identity/background leakage:
  - **Training:** 37 pairs (`74` videos: `37 REAL`, `37 FAKE`)
  - **Validation:** 8 pairs (`16` videos: `8 REAL`, `8 FAKE`)
  - **Held-Out Test:** 8 pairs (`16` videos: `8 REAL`, `8 FAKE`)
- **Data Preprocessing (`ml/prepare_dataset.py` & `backend/services/video_forensics.py`):**
  - Samples `10` evenly spaced frames via `np.linspace(0, total_frames - 1, 10, dtype=int)`.
  - Converts `BGR -> RGB` and resizes each frame to `224 × 224` (`uint8` `[0, 255]`).

*Note: Raw dataset videos, processed `.npy` arrays, and `.keras` model weights are excluded from Git tracking via `.gitignore`.*

---

## CNN-LSTM Model & Explainability

- **Saved Artifact:** `models/truthframe_cnn_lstm.keras` (`2,979,521` total parameters; `2,257,984` non-trainable, `721,537` trainable).
- **Layer Stack:**
  1. `InputLayer`: `(None, 10, 224, 224, 3)`
  2. `Rescaling`: `scale = 1/127.5`, `offset = -1` (normalizes `[0, 255]` to `[-1, 1]`)
  3. `TimeDistributed(mobilenetv2_1.00_224)`: Spatial feature extraction ending at `out_relu (7×7×1280)` + `GlobalAveragePooling2D (1280)`
  4. `LSTM(128)` → `Dropout(0.4)` → `Dense(1, sigmoid)` (output represents `FAKE` score)
- **Grad-CAM Implementation (`backend/services/model_service.py`):**
  - Validated experimentally using `tf.GradientTape` from the pre-sigmoid logit to `out_relu`.
  - **Documented Limitations:** Coarse `7×7` spatial grid upsampled to `224×224`, frozen ImageNet convolutional filters, and sequence-coupled LSTM gradients (indicating sequence-level sensitivity, not single-frame tampering segmentation).

Further technical details are available in [docs/technical_documentation.md](docs/technical_documentation.md).

---

## Actual Evaluation Results

Generated reproducibly from `models/truthframe_cnn_lstm.keras` via `python ml/evaluate_model.py` and saved to [models/evaluation_metrics.json](models/evaluation_metrics.json):

| Split | Sample Count | Accuracy (@ 0.50) | Precision (FAKE) | Recall (FAKE) | F1-Score | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Held-Out Test** | 16 (8 REAL / 8 FAKE) | **50.0%** | 0.50 | 0.50 | 0.50 | **0.5469** | 0.2600 |
| **Validation** | 16 (8 REAL / 8 FAKE) | **50.0%** | 0.50 | 0.375 | 0.4286 | **0.6094** | 0.2572 |

- **Test Confusion Matrix (`n = 16`, threshold `0.50`):** `TN = 4, FP = 4, FN = 4, TP = 4`.
- **Validation-Only Experimental Uncertainty Band `[0.42, 0.58]`:** Flags `4/16` validation samples (`58.33%` accuracy on the remaining `12` decided validation samples) and `7/16` test samples as `INCONCLUSIVE`. Because `n = 16` is very small, calibration and thresholds remain strictly experimental.

---

## Installation & Execution

### Prerequisites
- Python `3.12+`
- Node.js `20+` and npm

### 1. Backend Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the reproducible evaluation script (requires local `models/truthframe_cnn_lstm.keras` and `dataset/processed/`):
```powershell
python ml/evaluate_model.py
```

Start the FastAPI backend:
```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Running Automated Tests
Backend tests (`pytest` + FastAPI `TestClient`):
```powershell
.\.venv\Scripts\python.exe -m pytest
```

Frontend build, lint, and unit tests (`Vitest` + React Testing Library):
```powershell
cd frontend
npm run build
npm run lint
npm test
```

---

## API Documentation

Complete endpoint reference is located in [docs/api.md](docs/api.md) and served interactively at `http://127.0.0.1:8000/docs`.

Key routes:
- `GET /api/health` — Readiness & component status
- `GET /api/system` — Runtime model & security specifications
- `POST /api/analyze` (and legacy `POST /analyze`) — Video screening, metadata, quality timeline, Grad-CAM, and SQLite persistence
- `GET /api/history`, `GET /api/history/{id}`, `DELETE /api/history/{id}`, `DELETE /api/history?confirm=true` — Persistent ledger management
- `GET /api/reports/{id}/pdf` — Downloadable PDF forensic report
- `GET /api/evaluation` — Verified validation & test evaluation telemetry

---

## Project Structure & Screenshots Guide

```text
TruthFrame/
├── backend/
│   ├── core/          # Configuration & structured logging
│   ├── db/            # SQLite forensic ledger schema & CRUD
│   ├── routers/       # FastAPI modular endpoints
│   ├── schemas/       # Pydantic v2 request/response models
│   ├── services/      # Video forensics, CNN-LSTM + Grad-CAM, calibration, PDF, evaluation
│   └── main.py        # FastAPI app factory & lifespan
├── docs/              # Architecture diagrams, API docs, technical methodology
├── frontend/
│   └── src/
│       ├── api/       # Typed REST client
│       ├── components/# Forensic detail view, SVG charts, evaluation, methodology, system info
│       └── types/     # TypeScript domain models
├── ml/                # Dataset audit, pair-aware splitter, preprocessing & evaluation scripts
├── models/            # Saved evaluation_metrics.json (weights gitignored)
├── tests/             # Pytest suite covering API, SQLite, forensics, and ML pipeline
└── requirements.txt
```

### Demonstration Views (Dashboard Walkthrough)
1. **Overview Dashboard:** Displays SQLite screening counts, preliminary benchmark summary (`50.0%` on `16` test videos), and recent ledger activity.
2. **New Analysis:** Drag-and-drop upload with client/server validation, Verdict + Confidence bars, Forensic Evidence Ledger (with copyable SHA-256), Temporal Quality SVG timeline, 10-frame Original vs. Grad-CAM inspector, and PDF Export.
3. **Analysis History & Forensic Reports:** Searchable/filterable SQLite ledger with detail inspection, deletion, and PDF export tracking.
4. **Model Evaluation:** Interactive Test (`n=16`) vs. Validation (`n=16`) confusion matrix, ROC curve, probability distribution against the `[0.42, 0.58]` band, and validation-only threshold sweep.

---

### Project Scope and Limitations

TruthFrame AI is an experimental deepfake video analysis platform designed to identify potential video manipulations using a CNN-LSTM-based deep learning model.

The system analyses sampled video frames and provides:
- REAL, FAKE, or INCONCLUSIVE predictions.
- Prediction scores and confidence information.
- Grad-CAM-based visual explanations.
- Temporal and forensic metadata analysis.
- Downloadable PDF analysis reports.

**Limitations:** The current model was evaluated on a small dataset, and its measured test accuracy was approximately 50%. Therefore, its predictions should be treated as preliminary screening results rather than definitive proof of authenticity or manipulation. Performance may vary on unseen videos and real-world content.
