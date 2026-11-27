"""PyTorch MobileNetV2 inference module for EuroSAT Satellite Image Classification."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

import config
from train_model import build_model, get_device, load_checkpoint


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before a trained model is available."""


class InvalidImageError(ValueError):
    """Raised when the provided input cannot be decoded as a valid image."""


@dataclass(frozen=True)
class LoadedClassifier:
    """Container holding a ready-to-serve PyTorch model and preprocessing pipeline."""

    model: torch.nn.Module
    device: torch.device
    class_names: tuple[str, ...]
    transform: transforms.Compose
    metadata: dict[str, Any]


_MODEL_CACHE: dict[Path, LoadedClassifier] = {}


def build_inference_transform(
    image_size: tuple[int, int] = config.IMAGE_SIZE,
    mean: tuple[float, float, float] = config.IMAGENET_MEAN,
    std: tuple[float, float, float] = config.IMAGENET_STD,
) -> transforms.Compose:
    """Create the deterministic preprocessing pipeline matching training/evaluation."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def load_trained_model(
    model_path: Path = config.MODEL_PATH,
    force_reload: bool = False,
) -> LoadedClassifier:
    """Load and cache the trained MobileNetV2 checkpoint safely on CPU/GPU."""
    resolved_path = Path(model_path).resolve()
    if not force_reload and resolved_path in _MODEL_CACHE:
        return _MODEL_CACHE[resolved_path]

    if not resolved_path.exists():
        raise ModelNotReadyError(
            f"Trained model not found at '{resolved_path}'. Train the model first."
        )

    device = get_device()
    try:
        checkpoint = load_checkpoint(resolved_path, map_location=device)
        class_names = tuple(checkpoint.get("class_names") or config.CLASS_NAMES)
        num_classes = int(checkpoint.get("num_classes") or len(class_names))
        if num_classes != len(class_names) or num_classes == 0:
            raise ValueError("Invalid class metadata in saved checkpoint.")

        image_size_seq = checkpoint.get("image_size") or config.IMAGE_SIZE
        image_size = (int(image_size_seq[0]), int(image_size_seq[1]))
        mean_seq = checkpoint.get("imagenet_mean") or config.IMAGENET_MEAN
        std_seq = checkpoint.get("imagenet_std") or config.IMAGENET_STD
        mean = (float(mean_seq[0]), float(mean_seq[1]), float(mean_seq[2]))
        std = (float(std_seq[0]), float(std_seq[1]), float(std_seq[2]))

        model = build_model(
            num_classes=num_classes,
            pretrained=False,
            freeze_backbone_layers=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
    except Exception as exc:
        raise ModelNotReadyError(f"Failed to load model checkpoint '{resolved_path}': {exc}") from exc

    metadata = {
        "architecture": checkpoint.get("architecture", config.MODEL_ARCHITECTURE),
        "epoch": checkpoint.get("epoch"),
        "stage": checkpoint.get("stage"),
        "val_acc": checkpoint.get("val_acc"),
        "val_loss": checkpoint.get("val_loss"),
        "num_classes": num_classes,
        "checkpoint_path": str(resolved_path),
    }

    classifier = LoadedClassifier(
        model=model,
        device=device,
        class_names=class_names,
        transform=build_inference_transform(image_size=image_size, mean=mean, std=std),
        metadata=metadata,
    )
    _MODEL_CACHE[resolved_path] = classifier
    return classifier


def _open_rgb_image(image_source: Any) -> Image.Image:
    """Decode an image path, bytes, stream, or PIL Image into a validated RGB Image."""
    try:
        if isinstance(image_source, Image.Image):
            return image_source.convert("RGB")

        if isinstance(image_source, (str, Path)):
            with Image.open(image_source) as img:
                img.load()
                return img.convert("RGB")

        if isinstance(image_source, (bytes, bytearray)):
            raw_bytes = bytes(image_source)
        elif hasattr(image_source, "stream"):
            stream = image_source.stream
            stream.seek(0)
            raw_bytes = stream.read()
        elif hasattr(image_source, "read"):
            if hasattr(image_source, "seek"):
                image_source.seek(0)
            raw_bytes = image_source.read()
        else:
            raise InvalidImageError("Unsupported image input type.")

        if not raw_bytes:
            raise InvalidImageError("Uploaded image file is empty.")

        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return img.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Invalid or corrupted image file.") from exc


def preprocess_image(
    image_source: Any,
    transform: transforms.Compose | None = None,
) -> torch.Tensor:
    """Preprocess an input image into a batched tensor matching training/evaluation."""
    rgb_image = _open_rgb_image(image_source)
    pipeline = transform or build_inference_transform()
    tensor = pipeline(rgb_image)
    return tensor.unsqueeze(0)


def predict_image(
    image_source: Any,
    model_path: Path = config.MODEL_PATH,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run MobileNetV2 inference on an image and return JSON-serializable results."""
    classifier = load_trained_model(model_path)
    input_batch = preprocess_image(image_source, transform=classifier.transform).to(
        classifier.device
    )

    with torch.inference_mode():
        logits = classifier.model(input_batch)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu()

    probs_list = probabilities.tolist()
    best_idx = int(torch.argmax(probabilities).item())
    best_class = classifier.class_names[best_idx]
    best_conf = float(probs_list[best_idx])

    ranked = sorted(
        (
            {
                "class_name": class_name,
                "confidence": round(float(prob), 6),
                "confidence_percent": round(float(prob) * 100.0, 2),
            }
            for class_name, prob in zip(classifier.class_names, probs_list)
        ),
        key=lambda item: item["confidence"],
        reverse=True,
    )

    all_probabilities = {
        class_name: round(float(prob), 6)
        for class_name, prob in zip(classifier.class_names, probs_list)
    }

    return {
        "predicted_class": best_class,
        "confidence": round(best_conf, 6),
        "confidence_percent": round(best_conf * 100.0, 2),
        "top_predictions": ranked[: max(1, min(top_k, len(ranked)))],
        "all_probabilities": all_probabilities,
        "model": classifier.metadata.get("architecture", config.MODEL_ARCHITECTURE),
    }
