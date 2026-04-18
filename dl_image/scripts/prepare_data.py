import random
import shutil
from pathlib import Path

from src.utils import RAW_DIR, TEST_DIR, TRAIN_DIR, VAL_DIR, count_images_in_folder, ensure_directories, save_json, set_seed


def clear_split_folder(split_dir: Path):
    if not split_dir.exists():
        return

    for item in split_dir.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def copy_files(file_paths, destination_dir: Path):
    destination_dir.mkdir(parents=True, exist_ok=True)
    for file_path in file_paths:
        shutil.copy2(file_path, destination_dir / file_path.name)


def split_class_images(image_paths, train_ratio=0.7, val_ratio=0.15):
    total_count = len(image_paths)
    train_count = int(total_count * train_ratio)
    val_count = int(total_count * val_ratio)

    train_files = image_paths[:train_count]
    val_files = image_paths[train_count:train_count + val_count]
    test_files = image_paths[train_count + val_count:]

    return train_files, val_files, test_files


def main():
    set_seed(42)
    ensure_directories()

    raw_data_dir = RAW_DIR / "all"
    if not raw_data_dir.exists():
        raise FileNotFoundError(
            f"Raw data not found at {raw_data_dir}. Please run download_data.py first."
        )

    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        clear_split_folder(split_dir)

    summary = {}

    for class_dir in sorted(raw_data_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        image_paths = sorted(class_dir.glob("*.*"))
        random.shuffle(image_paths)

        train_files, val_files, test_files = split_class_images(image_paths)

        copy_files(train_files, TRAIN_DIR / class_dir.name)
        copy_files(val_files, VAL_DIR / class_dir.name)
        copy_files(test_files, TEST_DIR / class_dir.name)

        summary[class_dir.name] = {
            "total": len(image_paths),
            "train": len(train_files),
            "val": len(val_files),
            "test": len(test_files),
        }

    save_json(summary, RAW_DIR / "split_summary.json")

    print("Data preparation is complete.\n")
    print("Train counts:", count_images_in_folder(TRAIN_DIR))
    print("Val counts:", count_images_in_folder(VAL_DIR))
    print("Test counts:", count_images_in_folder(TEST_DIR))


if __name__ == "__main__":
    main()