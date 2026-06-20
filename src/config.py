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
# Training
# =========================
BATCH_SIZE = 32
NUM_WORKERS = 0      # Windows
EPOCHS = 10
LEARNING_RATE = 0.001

# =========================
# Model
# =========================
NUM_CLASSES = 38      # Number of Classes

# =========================
# Device
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Save Directory
# =========================
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)