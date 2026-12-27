"""Central configuration for the SignFlow ASL recognition pipeline."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
TESTS_DIR = ROOT_DIR / "tests"
FRONTEND_DIR = ROOT_DIR / "frontend"
FRONTEND_PUBLIC_MODELS = FRONTEND_DIR / "public" / "models"
FRONTEND_SAMPLE_LANDMARKS = FRONTEND_DIR / "src" / "ml" / "sampleLandmarks.ts"

CLASSES: list[str] = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES: int = len(CLASSES)
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: c for i, c in enumerate(CLASSES)}

FEATURE_DIM: int = 88
NUM_LANDMARKS: int = 21
SEED: int = 42

# External model & dataset URLs / repos
MEDIAPIPE_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = MODELS_DIR / "hand_landmarker.task"

SID220_REPO_ID = "sid220/asl-now-fingerspelling"
MARXULIA_REPO_ID = "Marxulia/asl_sign_languages_alphabets_v03"
MARXULIA_PARQUET_FILE = "data/train-00000-of-00001.parquet"

# Artifacts
SPLITS_PATH = DATA_PROCESSED / "dataset_splits.npz"
CLEANING_REPORT_PATH = DATA_PROCESSED / "cleaning_report.json"
PYTORCH_MODEL_PATH = MODELS_DIR / "asl_landmark_net.pt"
ONNX_MODEL_PATH = MODELS_DIR / "asl_landmark_net.onnx"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVAL_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrix.png"
PARITY_FIXTURE_PATH = TESTS_DIR / "parity_fixture.json"

# Training defaults
HIDDEN_DIM: int = 256
DROPOUT: float = 0.20
BATCH_SIZE: int = 128
MAX_EPOCHS: int = 120
EARLY_STOPPING_PATIENCE: int = 18
LEARNING_RATE: float = 1.5e-3
WEIGHT_DECAY: float = 1e-2
LABEL_SMOOTHING: float = 0.05
