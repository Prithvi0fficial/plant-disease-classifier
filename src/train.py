import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.config import (
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    CHECKPOINT_DIR,
)

from src.model import load_model
from src.dataloader import train_loader, val_loader
from src.utils import calculate_accuracy, save_checkpoint


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer,
    device,
):
    """
    Train the model for one epoch.

    Returns:
        tuple:
            (average_loss, average_accuracy)
    """

    model.train()

    running_loss = 0.0
    running_acc = 0.0

    progress_bar = tqdm(
        loader,
        desc="Training",
        leave=False,
    )

    for images, labels in progress_bar:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        acc = calculate_accuracy(outputs, labels)

        running_loss += loss.item()
        running_acc += acc

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            acc=f"{acc:.4f}",
        )

    epoch_loss = running_loss / len(loader)
    epoch_acc = running_acc / len(loader)

    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    loader,
    criterion,
    device,
):
    """
    Validate the model.

    Returns:
        tuple:
            (average_loss, average_accuracy)
    """

    model.eval()

    running_loss = 0.0
    running_acc = 0.0

    with torch.no_grad():

        progress_bar = tqdm(
            loader,
            desc="Validation",
            leave=False,
        )

        for images, labels in progress_bar:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            acc = calculate_accuracy(outputs, labels)

            running_loss += loss.item()
            running_acc += acc

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{acc:.4f}",
            )

    epoch_loss = running_loss / len(loader)
    epoch_acc = running_acc / len(loader)

    return epoch_loss, epoch_acc


def main():

    print(f"\nUsing device: {DEVICE}\n")

    model = load_model().to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.classifier.parameters(),
        lr=LEARNING_RATE,
    )

    best_accuracy = 0.0

    print("Starting Training...\n")

    for epoch in range(EPOCHS):

        print(f"Epoch [{epoch + 1}/{EPOCHS}]")

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE,
        )

        val_loss, val_acc = validate(
            model,
            val_loader,
            criterion,
            DEVICE,
        )

        print(
            f"Train Loss : {train_loss:.4f} | "
            f"Train Acc : {train_acc:.4f}"
        )

        print(
            f"Val Loss   : {val_loss:.4f} | "
            f"Val Acc   : {val_acc:.4f}"
        )

        if val_acc > best_accuracy:

            best_accuracy = val_acc

            save_checkpoint(
                model,
                CHECKPOINT_DIR / "best_model.pth",
            )

            print("✅ Best model saved.")

        print("-" * 60)

    print("\nTraining Complete!")
    print(f"Best Validation Accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()