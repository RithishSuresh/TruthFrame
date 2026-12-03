"""Central configuration for the TruthFrame AI backend."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MODEL_PATH = Path(
    os.getenv("TRUTHFRAME_MODEL_PATH", BASE_DIR / "models" / "truthframe_cnn_lstm.keras")
)
EVALUATION_METRICS_PATH = Path(
    os.getenv("TRUTHFRAME_EVAL_PATH", BASE_DIR / "models" / "evaluation_metrics.json")
)
DB_PATH = Path(
    os.getenv("TRUTHFRAME_DB_PATH", BASE_DIR / "backend" / "data" / "truthframe.db")
)

APP_TITLE = "TruthFrame AI"
APP_DESCRIPTION = (
    "Explainable Temporal Deepfake Detection and Digital Video Forensics Platform"
)
APP_VERSION = "2.0.0"

MODEL_NAME = "TruthFrame_CNN_LSTM"
MODEL_VERSION = "1.0.0"
MODEL_ARCHITECTURE = "MobileNetV2 (ImageNet frozen) + LSTM(128) + Dense(1, sigmoid)"

NUM_FRAMES = 10
IMAGE_SIZE = (224, 224)
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "TRUTHFRAME_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
    ).split(",")
    if origin.strip()
]

# Experimental decision band (validated strictly on validation split n=16).
# Probabilities inside [INCONCLUSIVE_LOW, INCONCLUSIVE_HIGH] are flagged INCONCLUSIVE.
DEFAULT_INCONCLUSIVE_LOW = 0.42
DEFAULT_INCONCLUSIVE_HIGH = 0.58
DEFAULT_DECISION_THRESHOLD = 0.50
