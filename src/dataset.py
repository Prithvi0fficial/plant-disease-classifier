from torchvision.datasets import ImageFolder

from src.config import TRAIN_DIR, VAL_DIR
from src.transforms import train_transform, val_transform

train_dataset = ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

val_dataset = ImageFolder(
    VAL_DIR,
    transform=val_transform
)