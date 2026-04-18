from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from torchvision.datasets import CIFAR10, FakeData

from src.utils import CLASS_ID_TO_NAME, RAW_DIR, ensure_directories, save_json, set_seed


def save_rgb_array_as_image(image_array: np.ndarray, save_path: Path):
    bgr_image = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(save_path), bgr_image)


def export_cifar10_subset(raw_output_dir: Path):
    print("Downloading CIFAR-10 dataset...")
    dataset_root = RAW_DIR / "torchvision_cache"

    train_dataset = CIFAR10(root=dataset_root, train=True, download=True)
    test_dataset = CIFAR10(root=dataset_root, train=False, download=True)

    combined_images = np.concatenate([train_dataset.data, test_dataset.data], axis=0)
    combined_targets = np.array(train_dataset.targets + test_dataset.targets)

    counts = {name: 0 for name in CLASS_ID_TO_NAME.values()}

    for image, label_id in zip(combined_images, combined_targets):
        if label_id not in CLASS_ID_TO_NAME:
            continue

        class_name = CLASS_ID_TO_NAME[int(label_id)]
        class_dir = raw_output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        file_name = f"{class_name}_{counts[class_name]:04d}.png"
        save_rgb_array_as_image(image, class_dir / file_name)
        counts[class_name] += 1

    return {
        "dataset_name": "CIFAR-10",
        "classes": list(CLASS_ID_TO_NAME.values()),
        "image_counts": counts,
    }


def export_fake_data_fallback(raw_output_dir: Path, num_samples: int = 400):
    print("CIFAR-10 download failed. Creating a FakeData fallback dataset...")
    fallback_dataset = FakeData(
        size=num_samples,
        image_size=(3, 32, 32),
        num_classes=2,
        transform=None,
    )

    counts = {name: 0 for name in CLASS_ID_TO_NAME.values()}

    for image, label_id in fallback_dataset:
        class_name = CLASS_ID_TO_NAME[int(label_id)]
        class_dir = raw_output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        if isinstance(image, Image.Image):
            image_array = np.array(image.convert("RGB"))
        else:
            image_array = np.array(image)

        file_name = f"{class_name}_{counts[class_name]:04d}.png"
        save_rgb_array_as_image(image_array, class_dir / file_name)
        counts[class_name] += 1

    return {
        "dataset_name": "FakeData fallback",
        "classes": list(CLASS_ID_TO_NAME.values()),
        "image_counts": counts,
        "note": "Synthetic data was used because the public download was unavailable.",
    }


def main():
    set_seed(42)
    ensure_directories()

    raw_output_dir = RAW_DIR / "all"
    raw_output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = RAW_DIR / "dataset_info.json"

    try:
        metadata = export_cifar10_subset(raw_output_dir)
    except Exception as error:
        print(f"Primary download error: {error}")
        metadata = export_fake_data_fallback(raw_output_dir)

    save_json(metadata, metadata_path)
    print("\nSaved raw images to:", raw_output_dir)
    print("Saved dataset info to:", metadata_path)
    print("Image counts:", metadata["image_counts"])


if __name__ == "__main__":
    main()