import torch


def calculate_accuracy(outputs, labels):
    """
    Calculate classification accuracy.
    """
    _, predictions = torch.max(outputs, 1)
    correct = (predictions == labels).sum().item()

    accuracy = correct / labels.size(0)

    return accuracy


def save_checkpoint(model, filepath):
    """
    Save model weights.
    """
    torch.save(model.state_dict(), filepath)


def load_checkpoint(model, filepath, device):
    """
    Load saved model weights.
    """
    model.load_state_dict(
        torch.load(filepath, map_location=device)
    )

    return model


def count_trainable_parameters(model):
    """
    Count trainable parameters.
    """
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )