"""Configuration and curated 75-sign vocabulary for conversational ASL recognition."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_WORD_DIR = ROOT_DIR / "data" / "asl_citizen_conv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

WORD_DATASET_NPZ = DATA_WORD_DIR / "asl_word_sequences.npz"
WORD_PT_PATH = MODELS_DIR / "asl_word_net.pt"
WORD_ONNX_PATH = MODELS_DIR / "asl_word_net.onnx"
WORD_METADATA_PATH = MODELS_DIR / "word_model_metadata.json"
WORD_HISTORY_PATH = MODELS_DIR / "word_training_history.json"
DEMO_WORD_SEQUENCES_PATH = MODELS_DIR / "demo_word_sequences.json"
WORD_EVAL_PATH = REPORTS_DIR / "word_evaluation_summary.json"
WORD_CM_PATH = REPORTS_DIR / "word_confusion_matrix.png"
POSE_LANDMARKER_PATH = MODELS_DIR / "pose_landmarker_lite.task"

POSE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

SIGN_CATEGORIES: dict[str, list[str]] = {
    "Greetings & Social": [
        "HELLO",
        "BYE",
        "THANK YOU",
        "PLEASE",
        "SORRY",
        "WELCOME",
        "YES",
        "NO",
        "FINE",
        "MAYBE",
        "NICE",
        "MEET",
    ],
    "Pronouns & People": [
        "ME",
        "YOU",
        "MY",
        "WE",
        "FRIEND",
        "FAMILY",
        "MOTHER",
        "FATHER",
        "DOCTOR",
        "TEACHER",
    ],
    "Questions": [
        "WHAT",
        "WHERE",
        "WHO",
        "WHEN",
        "WHY",
        "HOW",
    ],
    "Actions & Verbs": [
        "HELP",
        "WANT",
        "NEED",
        "LIKE",
        "LOVE",
        "GO",
        "COME",
        "EAT",
        "DRINK",
        "SLEEP",
        "WORK",
        "WAIT",
        "STOP",
        "FINISH",
        "KNOW",
        "UNDERSTAND",
        "SEE",
        "GIVE",
    ],
    "Places & Things": [
        "NAME",
        "WATER",
        "COFFEE",
        "HOME",
        "SCHOOL",
        "HOSPITAL",
        "BATHROOM",
        "TIME",
        "BOOK",
        "PHONE",
        "DEAF",
        "SIGN",
    ],
    "Feelings, States & Time": [
        "GOOD",
        "BAD",
        "HAPPY",
        "SAD",
        "TIRED",
        "SICK",
        "HUNGRY",
        "NOT",
        "MORE",
        "AGAIN",
        "MORNING",
        "NIGHT",
        "TODAY",
        "TOMORROW",
        "YESTERDAY",
        "NOW",
        "LATER",
    ],
}

CONVERSATIONAL_SIGNS: list[str] = [
    sign for signs in SIGN_CATEGORIES.values() for sign in signs
]
assert len(CONVERSATIONAL_SIGNS) == 75, f"Expected 75 signs, got {len(CONVERSATIONAL_SIGNS)}"
assert len(set(CONVERSATIONAL_SIGNS)) == 75, "Duplicate signs in CONVERSATIONAL_SIGNS"

SIGN_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(CONVERSATIONAL_SIGNS)}
SIGN_TO_CATEGORY: dict[str, str] = {
    s: cat for cat, signs in SIGN_CATEGORIES.items() for s in signs
}

# 11 upper-body MediaPipe Pose landmarks:
# 0=nose, 2=left_eye, 5=right_eye, 9=mouth_left, 10=mouth_right,
# 11=left_shoulder, 12=right_shoulder, 13=left_elbow, 14=right_elbow,
# 15=left_wrist, 16=right_wrist
POSE_INDICES: list[int] = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16]
NUM_POSE = len(POSE_INDICES)  # 11
NUM_HAND = 21

# Left-right swap pairs INSIDE the 11-point pose slice
POSE_MIRROR_PAIRS: list[tuple[int, int]] = [
    (1, 2),   # eye 2 <-> eye 5
    (3, 4),   # mouth 9 <-> mouth 10
    (5, 6),   # shoulder 11 <-> shoulder 12
    (7, 8),   # elbow 13 <-> elbow 14
    (9, 10),  # wrist 15 <-> wrist 16
]

SEQ_LEN = 32
INTERMEDIATE_LEN = 48  # Stored per clip so training can do temporal crop/speed aug

# Per-frame features:
#   pose_norm (11*2=22) + lh_body (21*2=42) + rh_body (21*2=42)
# + lh_shape (21*2=42) + rh_shape (21*2=42) + presence (2)
# + velocity of body_pos (106) = 298
BODY_POS_DIM = (NUM_POSE + NUM_HAND + NUM_HAND) * 2  # 106
WORD_FEATURE_DIM = BODY_POS_DIM + (NUM_HAND * 2) * 2 + 2 + BODY_POS_DIM  # 298

DATASET_REPO = "SorensenAI/asl-citizen-poses"
GITATTR_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/raw/main/.gitattributes"
RESOLVE_BASE_URL = f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/"
