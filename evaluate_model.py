"""Evaluate the trained PyTorch MobileNetV2 model on the untouched EuroSAT test split.

Loads ``model/mobilenetv2_eurosat.pth`` read-only, runs inference on the
4,050-image ``test`` split defined in ``dataset/splits.json``, computes overall
and per-class metrics (accuracy, precision, recall, F1-score), saves reports
under ``model/``, and saves evaluation plots under ``static/images/``.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from train_model import (
    build_model,
    create_dataloaders,
    get_device,
    load_checkpoint,
    load_split_datasets,
)

IMAGES_OUTPUT_DIR = config.BASE_DIR / "static" / "images"
CONFUSION_MATRIX_PATH = IMAGES_OUTPUT_DIR / "confusion_matrix.png"
PER_CLASS_METRICS_PATH = IMAGES_OUTPUT_DIR / "per_class_metrics.png"
TRAINING_CURVES_PATH = IMAGES_OUTPUT_DIR / "training_curves.png"
METRICS_JSON_PATH = config.MODEL_DIR / "evaluation_metrics.json"
REPORT_TXT_PATH = config.MODEL_DIR / "classification_report.txt"


def load_trained_checkpoint_model(
    checkpoint_path: Path = config.MODEL_PATH,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the saved MobileNetV2 model weights and metadata read-only."""
    target_device = device or get_device()
    checkpoint = load_checkpoint(checkpoint_path, map_location=target_device)

    ckpt_classes = list(checkpoint.get("class_names", []))
    if ckpt_classes != list(config.CLASS_NAMES):
        raise ValueError(
            f"Checkpoint class names {ckpt_classes} do not match config.CLASS_NAMES {config.CLASS_NAMES}."
        )

    num_classes = int(checkpoint.get("num_classes", len(ckpt_classes)))
    if num_classes != 10:
        raise ValueError(f"Expected 10 EuroSAT classes, found {num_classes}.")

    model = build_model(
        num_classes=num_classes,
        pretrained=False,
        freeze_backbone_layers=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(target_device)
    model.eval()
    return model, checkpoint


def collect_test_predictions(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run inference over the test DataLoader and return targets, predictions, and loss."""
    criterion = torch.nn.CrossEntropyLoss()
    all_targets: list[int] = []
    all_preds: list[int] = []
    running_loss = 0.0
    total_samples = 0

    model.eval()
    with torch.inference_mode():
        for inputs, targets in test_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            loss = criterion(logits, targets)
            preds = logits.argmax(dim=1)

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

            all_targets.extend(targets.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = running_loss / max(total_samples, 1)
    return np.array(all_targets), np.array(all_preds), avg_loss


def compute_evaluation_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    test_loss: float,
) -> dict[str, Any]:
    """Compute overall, macro, weighted, and per-class evaluation metrics."""
    labels = list(range(len(class_names)))
    unique_true = sorted(set(y_true.tolist()))
    if unique_true != labels:
        raise ValueError(f"Expected all 10 class labels {labels} in test split, found {unique_true}.")

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_str = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    per_class = []
    for idx, name in enumerate(class_names):
        row_total = int(cm[idx].sum())
        class_acc = float(cm[idx, idx] / row_total) if row_total > 0 else 0.0
        per_class.append(
            {
                "class_name": name,
                "precision": float(per_p[idx]),
                "recall": float(per_r[idx]),
                "f1_score": float(per_f1[idx]),
                "accuracy": class_acc,
                "support": int(per_support[idx]),
            }
        )

    return {
        "total_test_samples": int(len(y_true)),
        "num_classes": len(class_names),
        "class_names": class_names,
        "test_loss": float(test_loss),
        "test_accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_str,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    test_accuracy: float,
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Save a visual confusion matrix showing both raw counts and row percentages."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(12, 9.5), dpi=150)
    sns.heatmap(
        cm_norm * 100.0,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Row Recall (%)"},
        linewidths=0.5,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=11, fontweight="bold", labelpad=10)
    ax.set_title(
        f"EuroSAT Test Split Confusion Matrix (n={int(cm.sum()):,}, Accuracy={test_accuracy * 100:.2f}%)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9.5)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_per_class_metrics(
    per_class: list[dict[str, Any]],
    output_path: Path = PER_CLASS_METRICS_PATH,
) -> Path:
    """Save a grouped bar chart of per-class precision, recall, and F1-score."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classes = [row["class_name"] for row in per_class]
    precision = [row["precision"] * 100.0 for row in per_class]
    recall = [row["recall"] * 100.0 for row in per_class]
    f1 = [row["f1_score"] * 100.0 for row in per_class]

    x = np.arange(len(classes))
    width = 0.26

    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=150)
    ax.bar(x - width, precision, width, label="Precision", color="#2563eb")
    ax.bar(x, recall, width, label="Recall", color="#f59e0b")
    ax.bar(x + width, f1, width, label="F1-Score", color="#10b981")

    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Per-Class Test Metrics — MobileNetV2 on EuroSAT RGB",
        fontsize=13,
        fontweight="bold",
        pad=32,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
    )

    for idx, val in enumerate(f1):
        ax.text(
            x[idx] + width,
            val + 1.2,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#065f46",
        )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_training_history(
    history: dict[str, list[float]],
    output_path: Path = TRAINING_CURVES_PATH,
) -> Path | None:
    """Save loss and accuracy curves from checkpoint history if available."""
    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    train_acc = history.get("train_acc", [])
    val_acc = history.get("val_acc", [])
    if not train_loss or not val_loss or not train_acc or not val_acc:
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(train_loss) + 1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    ax1.plot(epochs, train_loss, marker="o", label="Train Loss", color="#2563eb")
    ax1.plot(epochs, val_loss, marker="s", label="Val Loss", color="#ef4444")
    ax1.set_title("Loss Curve", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_xticks(epochs)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(epochs, [a * 100.0 for a in train_acc], marker="o", label="Train Acc", color="#2563eb")
    ax2.plot(epochs, [a * 100.0 for a in val_acc], marker="s", label="Val Acc", color="#10b981")
    ax2.set_title("Accuracy Curve", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()

    fig.suptitle("Saved Checkpoint Training History (MobileNetV2)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_evaluation_outputs(
    metrics: dict[str, Any],
    checkpoint: dict[str, Any],
    json_path: Path = METRICS_JSON_PATH,
    report_path: Path = REPORT_TXT_PATH,
) -> None:
    """Save JSON metrics and formatted text classification report inside ``model/``."""
    json_path.parent.mkdir(parents=True, exist_ok=True)

    json_payload = {
        "checkpoint": {
            "path": str(config.MODEL_PATH.relative_to(config.BASE_DIR)),
            "architecture": checkpoint.get("architecture"),
            "epoch": checkpoint.get("epoch"),
            "stage": checkpoint.get("stage"),
            "best_val_acc": checkpoint.get("val_acc"),
            "best_val_loss": checkpoint.get("val_loss"),
        },
        "test_evaluation": {
            key: value
            for key, value in metrics.items()
            if key != "classification_report_text"
        },
    }
    with json_path.open("w", encoding="utf-8") as fp:
        json.dump(json_payload, fp, indent=2)

    report_header = (
        "EuroSAT RGB Test Split Evaluation Report\n"
        f"Checkpoint: {config.MODEL_PATH.name} "
        f"(epoch={checkpoint.get('epoch')}, stage={checkpoint.get('stage')}, "
        f"val_acc={checkpoint.get('val_acc', 0.0) * 100:.2f}%)\n"
        f"Test Samples: {metrics['total_test_samples']:,} | "
        f"Test Loss: {metrics['test_loss']:.4f} | "
        f"Test Accuracy: {metrics['test_accuracy'] * 100:.2f}%\n"
        f"Macro    -> Precision: {metrics['macro_precision']:.4f}, "
        f"Recall: {metrics['macro_recall']:.4f}, F1: {metrics['macro_f1']:.4f}\n"
        f"Weighted -> Precision: {metrics['weighted_precision']:.4f}, "
        f"Recall: {metrics['weighted_recall']:.4f}, F1: {metrics['weighted_f1']:.4f}\n\n"
    )
    with report_path.open("w", encoding="utf-8") as fp:
        fp.write(report_header)
        fp.write(metrics["classification_report_text"])


def main() -> None:
    """Run read-only evaluation on the untouched EuroSAT test split."""
    device = get_device()
    model, checkpoint = load_trained_checkpoint_model(config.MODEL_PATH, device=device)

    datasets = load_split_datasets()
    dataloaders = create_dataloaders(datasets, batch_size=config.BATCH_SIZE, num_workers=0, device=device)
    test_dataset = datasets["test"]
    if len(test_dataset) != 4050:
        raise ValueError(f"Expected 4,050 test samples, got {len(test_dataset)}.")

    y_true, y_pred, test_loss = collect_test_predictions(model, dataloaders["test"], device)
    class_names = list(checkpoint["class_names"])
    metrics = compute_evaluation_metrics(y_true, y_pred, class_names, test_loss)

    cm = np.array(metrics["confusion_matrix"])
    cm_path = plot_confusion_matrix(cm, class_names, metrics["test_accuracy"])
    bars_path = plot_per_class_metrics(metrics["per_class"])
    history_path = plot_training_history(checkpoint.get("history") or {})
    save_evaluation_outputs(metrics, checkpoint)

    print("=" * 72)
    print("EuroSAT Test Evaluation Summary (Untouched Test Split Only)")
    print("=" * 72)
    print(f"Checkpoint      : {config.MODEL_PATH}")
    print(f"Test Samples    : {metrics['total_test_samples']:,}")
    print(f"Verified Classes: {metrics['num_classes']} ({', '.join(class_names)})")
    print(f"Test Loss       : {metrics['test_loss']:.4f}")
    print(f"Test Accuracy   : {metrics['test_accuracy'] * 100:.2f}% ({metrics['test_accuracy']:.4f})")
    print(
        f"Macro Avg       : Precision={metrics['macro_precision']:.4f}, "
        f"Recall={metrics['macro_recall']:.4f}, F1={metrics['macro_f1']:.4f}"
    )
    print(
        f"Weighted Avg    : Precision={metrics['weighted_precision']:.4f}, "
        f"Recall={metrics['weighted_recall']:.4f}, F1={metrics['weighted_f1']:.4f}"
    )
    print("-" * 72)
    print(metrics["classification_report_text"])
    print("-" * 72)
    print("Saved Evaluation Artifacts:")
    print(f"  - {METRICS_JSON_PATH}")
    print(f"  - {REPORT_TXT_PATH}")
    print(f"  - {cm_path}")
    print(f"  - {bars_path}")
    if history_path is not None:
        print(f"  - {history_path}")


if __name__ == "__main__":
    main()
