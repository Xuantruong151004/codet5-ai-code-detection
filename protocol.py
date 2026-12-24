"""Fixed experimental protocol and common paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "nguon"
DATA = ROOT / "data" / "splits"
RESULTS = ROOT / "ket_qua"
MODELS = ROOT / "models"
PRETRAINED = MODELS / "codet5-small-original"
SEED = 42
TRAIN_GENERATOR = "GEMINI"
HELD_OUT_GENERATOR = "CODESTRAL"
# These choices are fixed before model selection and held-out scoring.
MAX_TOKENS = 128
TRAIN_BATCH = 8
EVAL_BATCH = 16
EPOCHS = 2
ENCODER_LR = 5e-5
HEAD_LR = 1e-3
THREADS = 4
VALIDATION_THRESHOLDS = tuple(i / 100 for i in range(5, 96, 5))
EVALUATION_SPLITS = (
    "test_python", "test_generator", "test_repair_runtime", "test_repair_wrong",
    "droid_python", "droid_java",
)

