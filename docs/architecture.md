# TruthFrame AI — System Architecture & Technical Diagrams

## 1. System Architecture Diagram

```mermaid
flowchart LR
    U["User / Forensic Reviewer (Browser)"] -->|Upload Video & Inspect Dashboard| FE["React + TypeScript + Vite Dashboard"]
    FE -->|REST JSON / Multipart Upload| API["FastAPI Application (backend/main.py)"]

    subgraph Backend["Modular FastAPI Services"]
        API --> VAL["Upload Streaming & SHA-256 Validator"]
        VAL --> FOR["OpenCV Metadata & Temporal Quality Inspector"]
        FOR --> CNN["TruthFrameModelService (MobileNetV2 + LSTM)"]
        CNN --> GC["Sequence-Aware Grad-CAM (out_relu)"]
        CNN --> CAL["Experimental Calibration & INCONCLUSIVE Engine"]
        CAL --> DB["SQLite 3 Forensic Ledger (truthframe.db)"]
        DB --> PDF["ReportLab Forensic PDF Generator"]
        EVAL["Offline Evaluation JSON (models/evaluation_metrics.json)"] --> API
    end

    MODEL[("models/truthframe_cnn_lstm.keras")] -.-> CNN
```

---

## 2. Data Flow Diagram (Video Screening & Traceability)

```mermaid
sequenceDiagram
    actor User
    participant UI as React Forensic Dashboard
    participant API as FastAPI /api/analyze
    participant VF as video_forensics.py
    participant ML as model_service.py (CNN-LSTM + Grad-CAM)
    participant CAL as calibration_service.py
    participant DB as SQLite (truthframe.db)

    User->>UI: Select MP4/AVI/MOV/MKV (< 100 MB)
    UI->>API: POST /api/analyze (multipart/form-data)
    API->>VF: Stream chunks -> temp file + SHA-256 digest
    VF->>VF: Extract metadata + 10 sampled 224x224 frames + brightness/sharpness
    VF->>ML: uint8 tensor (10, 224, 224, 3)
    ML->>ML: Forward pass -> raw fake probability
    ML->>ML: GradientTape -> pre-sigmoid logit -> out_relu Grad-CAM overlays
    ML->>CAL: raw_fake_prob + validation-tuned band [0.42, 0.58]
    CAL-->>API: Verdict (REAL / FAKE / INCONCLUSIVE) + uncertainty notes
    API->>DB: Save ForensicLedger + metadata + thumbnails + Grad-CAM
    API-->>VF: Delete temporary uploaded video in finally block
    API-->>UI: Return AnalysisResponse JSON
    User->>UI: Click Download PDF Report
    UI->>API: GET /api/reports/{analysis_id}/pdf
    API->>DB: Fetch persisted AnalysisResponse
    API-->>User: Stream TruthFrame_<report_id>.pdf
```

---

## 3. ML Pipeline & Pair-Aware Splitting Diagram

```mermaid
flowchart TD
    RAW["dataset/raw/ (53 REAL + 53 FAKE = 106 videos)"] --> AUDIT["ml/dataset_audit.py -> audit_report.csv"]
    AUDIT --> SPLIT["ml/create_splits.py (Group by pair_id 1..53)"]
    SPLIT --> TR["Train Split: 37 pairs (74 videos)"]
    SPLIT --> VA["Validation Split: 8 pairs (16 videos)"]
    SPLIT --> TE["Held-Out Test Split: 8 pairs (16 videos)"]

    TR --> PREP["ml/prepare_dataset.py (10 evenly spaced 224x224 RGB frames)"]
    PREP --> MODEL["MobileNetV2 (ImageNet frozen) + LSTM(128) + Dropout(0.4) + Dense(1, sigmoid)"]
    VA --> CAL["Validation-Only Threshold & Platt Calibration Study (Experimental)"]
    MODEL --> EVAL["ml/evaluate_model.py -> models/evaluation_metrics.json"]
    TE --> EVAL
```

---

## 4. Database Schema Diagram (SQLite Ledger)

```mermaid
erDiagram
    ANALYSES {
        TEXT analysis_id PK "Unique ID e.g. TF-8DF9EB409A"
        TEXT report_id UK "Report ID e.g. RPT-20261203-XXXXXX"
        TEXT filename "Sanitized uploaded video filename"
        TEXT sha256_hash "64-char hex SHA-256 digest"
        TEXT prediction "REAL | FAKE | INCONCLUSIVE"
        TEXT raw_prediction "REAL | FAKE"
        REAL real_score "0.0 - 100.0"
        REAL fake_score "0.0 - 100.0"
        REAL confidence "max(real_score, fake_score)"
        TEXT model_version "e.g. 1.0.0"
        TEXT analyzed_at "UTC ISO-8601 timestamp"
        TEXT report_status "Ready for PDF Export | PDF Exported"
        REAL duration_seconds "Video duration in seconds"
        TEXT resolution "WIDTHxHEIGHT"
        REAL fps "Frames per second"
        INTEGER file_size_bytes "Uploaded file byte size"
        TEXT payload_json "Complete AnalysisResponse JSON (thumbnails, Grad-CAM, quality, ledger)"
    }
```
