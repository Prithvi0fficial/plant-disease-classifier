from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "PlantVillage"

TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

# Image Settings
IMAGE_SIZE = (256, 256)

# Training
BATCH_SIZE = 32
NUM_WORKERS = 0   # Windows