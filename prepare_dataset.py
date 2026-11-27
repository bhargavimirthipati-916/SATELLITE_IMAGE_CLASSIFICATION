"""Prepare and verify the EuroSAT RGB satellite image dataset.

Uses ``torchvision.datasets.EuroSAT`` to download the official/public EuroSAT
RGB dataset (10 land-use/land-cover classes, 27,000 images), verifies folder
structure and per-class counts, and writes a deterministic stratified
train/validation/test split manifest to ``dataset/splits.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

from sklearn.model_selection import train_test_split
from torchvision.datasets import EuroSAT

import config

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def download_eurosat(dataset_dir: Path = config.DATASET_DIR) -> EuroSAT:
    """Download and extract the official EuroSAT RGB dataset via torchvision."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    return EuroSAT(root=str(dataset_dir), download=True)


def verify_dataset_structure(
    eurosat_dir: Path = config.EUROSAT_DIR,
    expected_classes: Sequence[str] = config.CLASS_NAMES,
) -> dict[str, int]:
    """Verify all expected EuroSAT class directories exist and count images."""
    if not eurosat_dir.exists():
        raise FileNotFoundError(
            f"EuroSAT directory not found at '{eurosat_dir}'. "
            "Run prepare_dataset.py without --verify-only to download it."
        )

    actual_classes = sorted(p.name for p in eurosat_dir.iterdir() if p.is_dir())
    expected_sorted = sorted(expected_classes)

    missing_classes = [cls for cls in expected_sorted if cls not in actual_classes]
    unexpected_classes = [cls for cls in actual_classes if cls not in expected_sorted]

    if missing_classes:
        raise ValueError(
            f"Missing expected EuroSAT classes in '{eurosat_dir}': {missing_classes}"
        )
    if unexpected_classes:
        raise ValueError(
            f"Unexpected directories found in '{eurosat_dir}': {unexpected_classes}"
        )

    class_counts: dict[str, int] = {}
    for class_name in expected_sorted:
        class_dir = eurosat_dir / class_name
        count = sum(
            1
            for item in class_dir.iterdir()
            if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS
        )
        if count == 0:
            raise ValueError(f"Class directory '{class_dir}' contains no valid images.")
        class_counts[class_name] = count

    return class_counts


def create_stratified_splits(
    dataset: EuroSAT,
    train_ratio: float = config.TRAIN_SPLIT,
    val_ratio: float = config.VAL_SPLIT,
    test_ratio: float = config.TEST_SPLIT,
    seed: int = config.RANDOM_SEED,
    output_path: Path = config.SPLIT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Generate and save a deterministic stratified train/val/test split manifest."""
    total_ratio = round(train_ratio + val_ratio + test_ratio, 6)
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {total_ratio}"
        )

    indices = list(range(len(dataset)))
    targets = list(dataset.targets)

    train_idx, temp_idx, _, temp_targets = train_test_split(
        indices,
        targets,
        train_size=train_ratio,
        stratify=targets,
        random_state=seed,
    )

    relative_val_ratio = val_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=relative_val_ratio,
        stratify=temp_targets,
        random_state=seed,
    )

    manifest = {
        "dataset": "EuroSAT_RGB",
        "root": str(config.EUROSAT_DIR.relative_to(config.BASE_DIR)),
        "seed": seed,
        "classes": list(dataset.classes),
        "total_images": len(dataset),
        "ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "splits": {
            "train": sorted(train_idx),
            "val": sorted(val_idx),
            "test": sorted(test_idx),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)

    return manifest


def print_dataset_summary(
    class_counts: dict[str, int],
    manifest: dict[str, Any] | None = None,
) -> None:
    """Display a clear summary of EuroSAT classes, counts, and splits."""
    total_images = sum(class_counts.values())
    print(f"\nEuroSAT RGB Dataset Verified ({len(class_counts)} classes, {total_images} images):")
    for class_name, count in class_counts.items():
        print(f"  - {class_name:<22} {count:>5} images")

    if manifest is not None:
        counts = manifest["counts"]
        print("\nStratified Split Manifest:")
        print(f"  - Train: {counts['train']}")
        print(f"  - Val:   {counts['val']}")
        print(f"  - Test:  {counts['test']}")
        print(f"  - Saved: {config.SPLIT_MANIFEST_PATH}")


def load_existing_eurosat(dataset_dir: Path = config.DATASET_DIR) -> EuroSAT:
    """Load an already-downloaded EuroSAT dataset without triggering network access."""
    return EuroSAT(root=str(dataset_dir), download=False)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Download, verify, and split the official EuroSAT RGB dataset."
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an already-downloaded EuroSAT dataset without downloading.",
    )
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Download/verify dataset without writing dataset/splits.json.",
    )
    return parser.parse_args()


def main() -> None:
    """Run EuroSAT RGB download, verification, and stratified split creation."""
    args = parse_args()
    config.ensure_directories()

    if args.verify_only:
        dataset = load_existing_eurosat(config.DATASET_DIR)
    else:
        print(f"Downloading EuroSAT RGB dataset into '{config.DATASET_DIR}'...")
        dataset = download_eurosat(config.DATASET_DIR)

    class_counts = verify_dataset_structure(config.EUROSAT_DIR, config.CLASS_NAMES)

    manifest = None
    if not args.skip_splits:
        manifest = create_stratified_splits(dataset)
        split_distribution = Counter(dataset.targets[i] for i in manifest["splits"]["train"])
        if len(split_distribution) != len(config.CLASS_NAMES):
            raise RuntimeError("Stratified train split is missing one or more classes.")

    print_dataset_summary(class_counts, manifest)


if __name__ == "__main__":
    main()
