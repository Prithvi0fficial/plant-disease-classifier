from pathlib import Path
from datetime import datetime
import uuid

import torch
from PIL import Image
from torchvision import transforms

from src.config import (
    DEVICE,
    BEST_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    MODEL_VERSION,
    TOP_K,
    VAL_DIR,
)
from src.model import load_model


# -----------------------------
# Image Transform
# -----------------------------
image_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


# -----------------------------
# Load Model Once
# -----------------------------
_model = None
_class_names = None


def _load_class_names():
    """
    Load class names from dataset folders.
    """

    global _class_names

    if _class_names is None:
        _class_names = sorted(
            [folder.name for folder in VAL_DIR.iterdir() if folder.is_dir()]
        )

    return _class_names


def _load_trained_model():
    """
    Loads trained model only once.
    """

    global _model

    if _model is None:

        model = load_model()

        model.load_state_dict(
            torch.load(
                BEST_MODEL_PATH,
                map_location=DEVICE,
            )
        )

        model.to(DEVICE)
        model.eval()

        _model = model

    return _model


def _preprocess_image(image_path: str):

    image = Image.open(image_path).convert("RGB")

    image = image_transform(image)

    image = image.unsqueeze(0)

    return image.to(DEVICE)


def predict(image_path: str):

    image_path = Path(image_path)

    if not image_path.exists():

        return {
            "success": False,
            "message": "Image not found."
        }

    model = _load_trained_model()

    class_names = _load_class_names()

    image_tensor = _preprocess_image(image_path)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        top_probs, top_indices = torch.topk(
            probabilities,
            k=TOP_K,
        )

    top_probs = top_probs.squeeze().cpu().numpy()
    top_indices = top_indices.squeeze().cpu().numpy()

    top_predictions = []

    for probability, index in zip(top_probs, top_indices):

        top_predictions.append({
            "class": class_names[index],
            "confidence": round(float(probability * 100), 2),
        })

    confidence = top_predictions[0]["confidence"]

    unknown = confidence < (CONFIDENCE_THRESHOLD * 100)

    return {

        "success": True,

        "prediction_id": uuid.uuid4().hex,

        "timestamp": datetime.utcnow().isoformat(),

        "model_version": MODEL_VERSION,

        "prediction": (
            "Unknown"
            if unknown
            else top_predictions[0]["class"]
        ),

        "confidence": confidence,

        "unknown": unknown,

        "top3": top_predictions,
    }