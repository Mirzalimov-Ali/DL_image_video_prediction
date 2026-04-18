import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PLOTS_DIR = OUTPUTS_DIR / "plots"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

CLASS_ID_TO_NAME = {
    0: "airplane",
    8: "ship",
    9: "truck",
}

CLASS_NAME_TO_ID = {name: idx for idx, name in CLASS_ID_TO_NAME.items()}

IMAGE_SIZE = 128
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def ensure_directories():
    """Create the project directories if they do not exist."""
    for folder in [
        RAW_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        MODELS_DIR,
        PLOTS_DIR,
        PREDICTIONS_DIR,
    ]:
        folder.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    """Set random seed for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(data, path: Path):
    """Save a Python object to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_json(path: Path):
    """Load data from a JSON file."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_device():
    """
    Return CPU device.
    This project is intentionally CPU-friendly for beginners.
    """
    return torch.device("cpu")


def calculate_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Calculate batch accuracy from model outputs."""
    predictions = torch.argmax(logits, dim=1)
    correct = (predictions == labels).sum().item()
    return correct / labels.size(0)


def plot_training_history(history: dict, save_path: Path):
    """Save loss and accuracy curves after training."""
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], marker="o", label="Train Accuracy")
    plt.plot(epochs, history["val_acc"], marker="o", label="Val Accuracy")
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, save_path: Path):
    """Save confusion matrix image for the test results."""
    plt.figure(figsize=(6, 6))
    display = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=class_names,
        cmap="Blues",
        colorbar=False,
    )
    display.ax_.set_title("Confusion Matrix")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def count_images_in_folder(split_dir: Path):
    """Count images inside each class folder."""
    counts = {}
    if not split_dir.exists():
        return counts

    for class_dir in sorted(split_dir.iterdir()):
        if class_dir.is_dir():
            counts[class_dir.name] = len(list(class_dir.glob("*.*")))
    return counts