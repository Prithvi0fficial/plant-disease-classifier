import torch.nn as nn
from torchvision import models

from src.config import NUM_CLASSES


def load_model():
    """
    Loads a pretrained MobileNetV2 model
    and replaces the classifier for skin cancer classification.
    """

    model = models.mobilenet_v2(
        weights=models.MobileNet_V2_Weights.DEFAULT
    )

    # Freeze feature extractor
    for param in model.features.parameters():
        param.requires_grad = False

    # Replace classifier
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(1280, NUM_CLASSES)
    )

    return model
