from pathlib import Path
import torch

# =========================
# Project Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "PlantVillage"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

# =========================
# Image Settings
# =========================
IMAGE_SIZE = (256, 256)

# =========================
# Threshold
# =========================
CONFIDENCE_THRESHOLD = 0.70
TOP_K = 3
MODEL_VERSION = "MobileNetV2_v1.0"
# =========================
# Training
# =========================
BATCH_SIZE = 32
NUM_WORKERS = 0          # Windows
EPOCHS = 10
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

# =========================
# Model
# =========================
NUM_CLASSES = 38

# =========================
# Device
# =========================
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================
# Checkpoints
# =========================
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# Output Files
# =========================
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pth"