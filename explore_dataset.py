"""Explore and visualize the downloaded EuroSAT RGB dataset and split manifest.

Inspects ``dataset/eurosat/2750`` and ``dataset/splits.json``, verifies class-wise
image counts, train/validation/test split integrity, and image dimensions/modes,
and saves visualizations inside ``static/images/``.
"""

from __future__ import annotations

import json
import os
import random
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from torchvision.datasets import EuroSAT

import config

IMAGES_OUTPUT_DIR = config.BASE_DIR / "static" / "images"
CLASS_DISTRIBUTION_PATH = IMAGES_OUTPUT_DIR / "class_distribution.png"
SAMPLE_GRID_PATH = IMAGES_OUTPUT_DIR / "sample_grid.png"


def load_manifest(manifest_path: Path = config.SPLIT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and validate the stratified split manifest JSON."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at '{manifest_path}'. Run prepare_dataset.py first."
        )
    with manifest_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def load_dataset(dataset_dir: Path = config.DATASET_DIR) -> EuroSAT:
    """Load the already-downloaded EuroSAT RGB dataset without network access."""
    return EuroSAT(root=str(dataset_dir), download=False)


def verify_splits_and_counts(
    dataset: EuroSAT,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Verify class labels, split disjointness, coverage, and per-split class counts."""
    if list(dataset.classes) != list(config.CLASS_NAMES):
        raise ValueError(
            f"Dataset classes {dataset.classes} do not match config.CLASS_NAMES {config.CLASS_NAMES}"
        )
    if manifest.get("classes") != list(dataset.classes):
        raise ValueError("Manifest classes do not match EuroSAT dataset classes.")

    splits = manifest["splits"]
    train_idx = splits["train"]
    val_idx = splits["val"]
    test_idx = splits["test"]

    train_set = set(train_idx)
    val_set = set(val_idx)
    test_set = set(test_idx)

    if len(train_set) != len(train_idx) or len(val_set) != len(val_idx) or len(test_set) != len(test_idx):
        raise ValueError("Duplicate indices detected within one or more splits.")

    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("Data leakage detected: splits share overlapping indices.")

    total_expected = len(dataset)
    combined = train_set | val_set | test_set
    if len(combined) != total_expected or combined != set(range(total_expected)):
        raise ValueError(
            f"Split indices do not cover all {total_expected} dataset images cleanly."
        )

    targets = dataset.targets
    total_counter = Counter(targets)
    train_counter = Counter(targets[i] for i in train_idx)
    val_counter = Counter(targets[i] for i in val_idx)
    test_counter = Counter(targets[i] for i in test_idx)

    per_class: list[dict[str, Any]] = []
    for class_idx, class_name in enumerate(dataset.classes):
        total_c = total_counter[class_idx]
        train_c = train_counter[class_idx]
        val_c = val_counter[class_idx]
        test_c = test_counter[class_idx]
        if train_c + val_c + test_c != total_c:
            raise ValueError(f"Count mismatch for class '{class_name}'.")
        per_class.append(
            {
                "index": class_idx,
                "class_name": class_name,
                "total": total_c,
                "train": train_c,
                "val": val_c,
                "test": test_c,
            }
        )

    return {
        "total_images": total_expected,
        "num_classes": len(dataset.classes),
        "split_totals": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "per_class": per_class,
    }


def inspect_image_properties(dataset: EuroSAT) -> dict[str, Any]:
    """Verify image resolutions and color modes across all dataset files."""
    size_counts: Counter[tuple[int, int]] = Counter()
    mode_counts: Counter[str] = Counter()

    for path_str, _ in dataset.samples:
        with Image.open(path_str) as img:
            size_counts[img.size] += 1
            mode_counts[img.mode] += 1

    return {
        "sizes": {f"{w}x{h}": count for (w, h), count in size_counts.items()},
        "modes": dict(mode_counts),
    }


def plot_class_distributions(
    summary: dict[str, Any],
    output_path: Path = CLASS_DISTRIBUTION_PATH,
) -> Path:
    """Create and save overall and split-wise class distribution bar charts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = summary["per_class"]
    classes = [r["class_name"] for r in rows]
    totals = [r["total"] for r in rows]
    train_counts = [r["train"] for r in rows]
    val_counts = [r["val"] for r in rows]
    test_counts = [r["test"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=150)

    # Panel 1: Total class distribution
    y_pos = np.arange(len(classes))
    colors = plt.cm.tab10(np.linspace(0, 1, len(classes)))
    bars = ax1.barh(y_pos, totals, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(classes, fontsize=10)
    ax1.invert_yaxis()
    ax1.set_xlabel("Number of Images", fontsize=11)
    ax1.set_title(
        f"EuroSAT RGB Total Class Distribution ({summary['total_images']:,} images)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlim(0, max(totals) * 1.16)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, total in zip(bars, totals):
        ax1.text(
            bar.get_width() + 45,
            bar.get_y() + bar.get_height() / 2,
            f"{total:,}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="normal",
        )

    # Panel 2: Stacked Train / Val / Test distribution by class
    ax2.barh(y_pos, train_counts, label="Train (70%)", color="#2563eb", edgecolor="white", linewidth=0.5)
    ax2.barh(
        y_pos,
        val_counts,
        left=train_counts,
        label="Val (15%)",
        color="#f59e0b",
        edgecolor="white",
        linewidth=0.5,
    )
    train_val_left = [t + v for t, v in zip(train_counts, val_counts)]
    ax2.barh(
        y_pos,
        test_counts,
        left=train_val_left,
        label="Test (15%)",
        color="#10b981",
        edgecolor="white",
        linewidth=0.5,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(classes, fontsize=10)
    ax2.invert_yaxis()
    ax2.set_xlabel("Number of Images", fontsize=11)
    ax2.set_title(
        "Stratified Train / Validation / Test Distribution",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlim(0, max(totals) * 1.25)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=True,
    )

    for idx, (tr, va, te, tot) in enumerate(zip(train_counts, val_counts, test_counts, totals)):
        ax2.text(
            tot + 40,
            idx,
            f"{tr}/{va}/{te}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="#334155",
        )

    fig.suptitle(
        "EuroSAT RGB Dataset Exploration — Class & Split Breakdown",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_sample_grid(
    dataset: EuroSAT,
    samples_per_class: int = 4,
    seed: int = config.RANDOM_SEED,
    output_path: Path = SAMPLE_GRID_PATH,
) -> Path:
    """Create and save a deterministic grid of sample images from all 10 classes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    class_to_indices: dict[int, list[int]] = {i: [] for i in range(len(dataset.classes))}
    for idx, target in enumerate(dataset.targets):
        class_to_indices[target].append(idx)

    num_classes = len(dataset.classes)
    fig, axes = plt.subplots(
        num_classes,
        samples_per_class,
        figsize=(samples_per_class * 2.5 + 1.5, num_classes * 2.1),
        dpi=150,
    )

    for row_idx, class_name in enumerate(dataset.classes):
        chosen = rng.sample(class_to_indices[row_idx], k=samples_per_class)
        for col_idx, sample_idx in enumerate(chosen):
            ax = axes[row_idx, col_idx]
            img_path, _ = dataset.samples[sample_idx]
            with Image.open(img_path) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(0.8)
            if col_idx == 0:
                ax.set_ylabel(
                    f"{class_name}\n({len(class_to_indices[row_idx]):,})",
                    rotation=0,
                    labelpad=12,
                    ha="right",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )
            if row_idx == 0:
                ax.set_title(f"Sample {col_idx + 1}", fontsize=10, pad=6)

    fig.suptitle(
        "EuroSAT RGB Sample Image Grid (All 10 Land-Use / Land-Cover Classes)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def print_exploration_report(
    summary: dict[str, Any],
    image_props: dict[str, Any],
    chart_paths: list[Path],
) -> None:
    """Print verified dataset statistics and generated artifact paths."""
    print("=" * 72)
    print("EuroSAT RGB Dataset Exploration Summary")
    print("=" * 72)
    print(f"Total Images : {summary['total_images']:,}")
    print(f"Total Classes: {summary['num_classes']}")
    splits = summary["split_totals"]
    print(
        f"Split Totals : Train={splits['train']:,} | Val={splits['val']:,} | Test={splits['test']:,}"
    )
    print(f"Image Sizes  : {image_props['sizes']}")
    print(f"Color Modes  : {image_props['modes']}")
    print("-" * 72)
    print(f"{'Class Name':<24} {'Total':>7} {'Train':>7} {'Val':>7} {'Test':>7}")
    print("-" * 72)
    for row in summary["per_class"]:
        print(
            f"{row['class_name']:<24} "
            f"{row['total']:>7,} "
            f"{row['train']:>7,} "
            f"{row['val']:>7,} "
            f"{row['test']:>7,}"
        )
    print("-" * 72)
    print("Saved Visualizations:")
    for path in chart_paths:
        print(f"  - {path}")


def main() -> None:
    """Run dataset exploration, verification, and visualization generation."""
    manifest = load_manifest(config.SPLIT_MANIFEST_PATH)
    dataset = load_dataset(config.DATASET_DIR)
    summary = verify_splits_and_counts(dataset, manifest)
    image_props = inspect_image_properties(dataset)

    dist_path = plot_class_distributions(summary, CLASS_DISTRIBUTION_PATH)
    grid_path = plot_sample_grid(dataset, samples_per_class=4, output_path=SAMPLE_GRID_PATH)

    print_exploration_report(summary, image_props, [dist_path, grid_path])


if __name__ == "__main__":
    main()
