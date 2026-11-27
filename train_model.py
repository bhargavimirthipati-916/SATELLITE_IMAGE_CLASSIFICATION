"""PyTorch MobileNetV2 training and validation pipeline for EuroSAT RGB.

Provides leak-free dataset loading from ``dataset/splits.json``, 224x224
preprocessing with ImageNet normalization, ImageNet-pretrained MobileNetV2
with a 10-class EuroSAT classifier head, frozen-backbone + controlled
fine-tuning utilities, CPU-friendly DataLoaders, and ``.pth`` checkpointing.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.datasets import EuroSAT
from torchvision.models import MobileNet_V2_Weights

import config


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return the active compute device (CUDA if available, otherwise CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transforms(
    image_size: tuple[int, int] = config.IMAGE_SIZE,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training (augmented) and evaluation (deterministic) image transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


class EuroSATSplitDataset(Dataset):
    """Memory-efficient Dataset wrapper for a specific split of EuroSAT images."""

    def __init__(
        self,
        samples: Sequence[tuple[str, int]],
        indices: Sequence[int],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.indices = list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample_idx = self.indices[idx]
        image_path, label = self.samples[sample_idx]
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            if self.transform is not None:
                tensor = self.transform(rgb_img)
            else:
                tensor = transforms.ToTensor()(rgb_img)
        return tensor, label


def load_split_manifest(
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Load and validate the precomputed split manifest without modifying it."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Split manifest not found at '{manifest_path}'. Run prepare_dataset.py first."
        )
    with manifest_path.open("r", encoding="utf-8") as fp:
        manifest = json.load(fp)

    splits = manifest.get("splits", {})
    for split_name in ("train", "val", "test"):
        if split_name not in splits or not splits[split_name]:
            raise ValueError(f"Split '{split_name}' is missing or empty in '{manifest_path}'.")

    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise ValueError("Data leakage detected: overlapping indices in split manifest.")

    return manifest


def load_split_datasets(
    dataset_dir: Path = config.DATASET_DIR,
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
    image_size: tuple[int, int] = config.IMAGE_SIZE,
) -> dict[str, EuroSATSplitDataset]:
    """Create train, val, and test datasets from ``dataset/splits.json``."""
    manifest = load_split_manifest(manifest_path)
    base_dataset = EuroSAT(root=str(dataset_dir), download=False)

    if list(base_dataset.classes) != list(config.CLASS_NAMES):
        raise ValueError(
            f"Dataset classes {base_dataset.classes} do not match config.CLASS_NAMES {config.CLASS_NAMES}."
        )
    if manifest.get("classes") != list(base_dataset.classes):
        raise ValueError("Manifest classes do not match EuroSAT dataset classes.")

    train_transform, eval_transform = get_transforms(image_size)
    splits = manifest["splits"]

    return {
        "train": EuroSATSplitDataset(base_dataset.samples, splits["train"], train_transform),
        "val": EuroSATSplitDataset(base_dataset.samples, splits["val"], eval_transform),
        "test": EuroSATSplitDataset(base_dataset.samples, splits["test"], eval_transform),
    }


def create_dataloaders(
    datasets: dict[str, EuroSATSplitDataset],
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = 0,
    seed: int = config.RANDOM_SEED,
    device: torch.device | None = None,
) -> dict[str, DataLoader]:
    """Create deterministic, memory-conscious DataLoaders for train, val, and test."""
    use_pin_memory = device is not None and device.type == "cuda"
    generator = torch.Generator()
    generator.manual_seed(seed)

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
            generator=generator,
        ),
        "val": DataLoader(
            datasets["val"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=use_pin_memory,
        ),
    }


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all MobileNetV2 feature extractor weights while keeping classifier trainable."""
    for param in model.features.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_backbone_for_finetuning(
    model: nn.Module,
    unfreeze_last_n_blocks: int = 4,
) -> None:
    """Unfreeze the last ``N`` feature blocks of MobileNetV2 for controlled fine-tuning."""
    if unfreeze_last_n_blocks < 0:
        raise ValueError("unfreeze_last_n_blocks must be >= 0.")

    freeze_backbone(model)
    if unfreeze_last_n_blocks == 0:
        return

    feature_blocks = list(model.features.children())
    blocks_to_unfreeze = feature_blocks[-unfreeze_last_n_blocks:]
    for block in blocks_to_unfreeze:
        for param in block.parameters():
            param.requires_grad = True


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts for the model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
    }


def build_model(
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2,
    freeze_backbone_layers: bool = True,
) -> nn.Module:
    """Build MobileNetV2 with ImageNet weights and a custom EuroSAT classifier head."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    in_features = model.last_channel
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )

    if freeze_backbone_layers:
        freeze_backbone(model)

    return model


def build_optimizer(
    model: nn.Module,
    lr: float = config.LEARNING_RATE,
    weight_decay: float = 1e-4,
    backbone_lr_factor: float = 0.1,
) -> torch.optim.Optimizer:
    """Build AdamW optimizer with optional differential learning rate for fine-tuning."""
    backbone_params = [p for p in model.features.parameters() if p.requires_grad]
    classifier_params = [p for p in model.classifier.parameters() if p.requires_grad]

    param_groups: list[dict[str, Any]] = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": lr * backbone_lr_factor})
    if classifier_params:
        param_groups.append({"params": classifier_params, "lr": lr})

    if not param_groups:
        raise ValueError("Model has no trainable parameters.")

    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Run one training epoch and return average loss and accuracy."""
    model.train()
    # Keep completely frozen backbone layers in eval mode so ImageNet BN stats stay intact.
    if not any(p.requires_grad for p in model.features.parameters()):
        model.features.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate the model on a validation or test DataLoader without gradient tracking."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += batch_size

    return {
        "loss": running_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


def save_checkpoint(
    model: nn.Module,
    output_path: Path = config.MODEL_PATH,
    epoch: int = 0,
    val_loss: float | None = None,
    val_acc: float | None = None,
    history: dict[str, list[float]] | None = None,
    stage: str = "head_only",
) -> Path:
    """Save model weights and metadata as a PyTorch ``.pth`` checkpoint."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "architecture": config.MODEL_ARCHITECTURE,
        "num_classes": config.NUM_CLASSES,
        "class_names": list(config.CLASS_NAMES),
        "image_size": list(config.IMAGE_SIZE),
        "imagenet_mean": list(config.IMAGENET_MEAN),
        "imagenet_std": list(config.IMAGENET_STD),
        "epoch": epoch,
        "stage": stage,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "history": history or {},
        "model_state_dict": model.state_dict(),
    }
    torch.save(checkpoint, output_path)
    return output_path


def load_checkpoint(
    checkpoint_path: Path = config.MODEL_PATH,
    model: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a ``.pth`` checkpoint and optionally restore weights into ``model``."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at '{checkpoint_path}'.")
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=True)
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def train_and_evaluate(
    epochs: int = 5,
    fine_tune_epochs: int = 0,
    unfreeze_blocks: int = 4,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LEARNING_RATE,
    fine_tune_lr: float = 5e-5,
    num_workers: int = 0,
    seed: int = config.RANDOM_SEED,
    pretrained: bool = True,
    output_path: Path = config.MODEL_PATH,
) -> dict[str, Any]:
    """Execute Stage 1 (frozen backbone) and optional Stage 2 (fine-tuning) training."""
    set_seed(seed)
    config.ensure_directories()
    device = get_device()

    datasets = load_split_datasets()
    dataloaders = create_dataloaders(
        datasets,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        device=device,
    )

    model = build_model(
        num_classes=config.NUM_CLASSES,
        pretrained=pretrained,
        freeze_backbone_layers=True,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    # Stage 1: Train classifier head with frozen MobileNetV2 backbone
    optimizer = build_optimizer(model, lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, dataloaders["train"], criterion, optimizer, device)
        val_metrics = validate_one_epoch(model, dataloaders["val"], criterion, device)
        scheduler.step(val_metrics["accuracy"])

        history["train_loss"].append(train_metrics["loss"])
        history["train_acc"].append(train_metrics["accuracy"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        print(
            f"[Stage 1 | Epoch {epoch}/{epochs}] "
            f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint(
                model,
                output_path=output_path,
                epoch=epoch,
                val_loss=val_metrics["loss"],
                val_acc=val_metrics["accuracy"],
                history=history,
                stage="head_only",
            )

    # Stage 2: Controlled fine-tuning of top MobileNetV2 blocks
    if fine_tune_epochs > 0:
        model.load_state_dict(best_state)
        unfreeze_backbone_for_finetuning(model, unfreeze_last_n_blocks=unfreeze_blocks)
        ft_optimizer = build_optimizer(model, lr=fine_tune_lr, backbone_lr_factor=0.2)
        ft_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            ft_optimizer, mode="max", factor=0.5, patience=2
        )

        for ft_epoch in range(1, fine_tune_epochs + 1):
            global_epoch = epochs + ft_epoch
            train_metrics = train_one_epoch(
                model, dataloaders["train"], criterion, ft_optimizer, device
            )
            val_metrics = validate_one_epoch(model, dataloaders["val"], criterion, device)
            ft_scheduler.step(val_metrics["accuracy"])

            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["accuracy"])
            history["val_loss"].append(val_metrics["loss"])
            history["val_acc"].append(val_metrics["accuracy"])

            print(
                f"[Stage 2 | Epoch {ft_epoch}/{fine_tune_epochs}] "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f}"
            )

            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                best_state = copy.deepcopy(model.state_dict())
                save_checkpoint(
                    model,
                    output_path=output_path,
                    epoch=global_epoch,
                    val_loss=val_metrics["loss"],
                    val_acc=val_metrics["accuracy"],
                    history=history,
                    stage="fine_tuned",
                )

    model.load_state_dict(best_state)
    return {
        "best_val_acc": best_val_acc,
        "checkpoint_path": str(output_path),
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for MobileNetV2 training."""
    parser = argparse.ArgumentParser(
        description="Train PyTorch MobileNetV2 on the EuroSAT RGB dataset."
    )
    parser.add_argument("--epochs", type=int, default=5, help="Stage 1 head-only epochs.")
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=0,
        help="Stage 2 fine-tuning epochs (0 disables fine-tuning).",
    )
    parser.add_argument(
        "--unfreeze-blocks",
        type=int,
        default=4,
        help="Number of final MobileNetV2 feature blocks to unfreeze during Stage 2.",
    )
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size.")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Stage 1 LR.")
    parser.add_argument("--fine-tune-lr", type=float, default=5e-5, help="Stage 2 LR.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader worker count.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed.")
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize MobileNetV2 without ImageNet pretrained weights.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.MODEL_PATH,
        help="Output .pth checkpoint path.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point for training the MobileNetV2 EuroSAT classifier."""
    args = parse_args()
    summary = train_and_evaluate(
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        unfreeze_blocks=args.unfreeze_blocks,
        batch_size=args.batch_size,
        lr=args.lr,
        fine_tune_lr=args.fine_tune_lr,
        num_workers=args.num_workers,
        seed=args.seed,
        pretrained=not args.no_pretrained,
        output_path=args.output,
    )
    print(
        f"Training complete. Best val_acc={summary['best_val_acc']:.4f}, "
        f"checkpoint saved to '{summary['checkpoint_path']}'."
    )


if __name__ == "__main__":
    main()
