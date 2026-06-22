import torch
# import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# from src.config import VAL_DIR
from src.dataloader import val_loader
from src.model import load_model


def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load validation loader

    # Load model
    model = load_model()
    model.load_state_dict(torch.load("checkpoints/best_model.pth", map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(
        all_labels,
        all_preds,
        average="weighted",
        zero_division=0,
    )
    recall = recall_score(
        all_labels,
        all_preds,
        average="weighted",
        zero_division=0,
    )
    f1 = f1_score(
        all_labels,
        all_preds,
        average="weighted",
        zero_division=0,
    )

    print("\n========== Evaluation ==========")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    class_names = val_loader.dataset.classes

    print("\n========== Classification Report ==========\n")
    print(
        classification_report(
            all_labels,
            all_preds,
            target_names=class_names,
            zero_division=0,
        )
    )

    print("\n========== Confusion Matrix ==========\n")
    print(confusion_matrix(all_labels, all_preds))


if __name__ == "__main__":
    evaluate()