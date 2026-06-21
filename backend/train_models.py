"""Training routines for traditional and deep LULC classifiers.

The functions here perform real training when called through the API. They are
kept deliberately compact so they can run on a local workstation; increase the
epoch/sample limits for a full research run.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import CLASS_NAMES, DATASET_DIR, IMAGE_SIZE, MODELS_DIR, RANDOM_SEED, RESULTS_DIR
from dataset_utils import iter_image_paths, load_json, save_json


METRICS_PATH = RESULTS_DIR / "metrics.json"
COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"


class LULCImageDataset:
    """Image dataset that preserves the required numeric LULC label order."""

    def __init__(self, transform=None, samples: list[tuple[Path, int]] | None = None):
        self.transform = transform
        self.samples = samples or [(path, label) for path, label, _ in iter_image_paths()]
        self.classes = CLASS_NAMES
        self.class_to_idx = {name: index for index, name in enumerate(CLASS_NAMES)}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if self.transform:
                image = self.transform(image)
        return image, label


def _append_metric(model_name: str, metrics: dict) -> dict:
    all_metrics = load_json(METRICS_PATH, {})
    all_metrics[model_name] = metrics
    save_json(METRICS_PATH, all_metrics)
    _write_comparison_csv(all_metrics)
    return metrics


def _write_comparison_csv(all_metrics: dict) -> None:
    rows = []
    for name, metrics in all_metrics.items():
        rows.append(
            {
                "model": name,
                "accuracy": metrics.get("accuracy"),
                "precision": metrics.get("precision"),
                "recall": metrics.get("recall"),
                "f1_score": metrics.get("f1_score"),
                "training_time_sec": metrics.get("training_time_sec"),
                "inference_time_ms": metrics.get("inference_time_ms"),
            }
        )
    with COMPARISON_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def _classification_metrics(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    training_time: float,
    inference_time_ms: float,
    extra: dict | None = None,
) -> dict:
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "model": model_name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(report["weighted avg"]["precision"]),
        "recall": float(report["weighted avg"]["recall"]),
        "f1_score": float(report["weighted avg"]["f1-score"]),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "class_report": report,
        "training_time_sec": round(training_time, 3),
        "inference_time_ms": round(inference_time_ms, 3),
    }
    if extra:
        metrics.update(extra)
    return _append_metric(model_name, metrics)


def load_flat_features(
    max_per_class: int = 1000, feature_size: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    seen = {class_name: 0 for class_name in CLASS_NAMES}
    for image_path, label, class_name in iter_image_paths():
        if seen[class_name] >= max_per_class:
            continue
        with Image.open(image_path) as image:
            image = image.convert("RGB").resize((feature_size, feature_size))
            features.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
            labels.append(label)
            seen[class_name] += 1
    if not features:
        raise RuntimeError(f"No images found in {DATASET_DIR}")
    return np.stack(features), np.asarray(labels)


def train_random_forest(max_per_class: int = 1000, feature_size: int = 64) -> dict:
    x, y = load_flat_features(max_per_class=max_per_class, feature_size=feature_size)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )
    model = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=False)),
            ("pca", PCA(n_components=min(128, x_train.shape[0] - 1), random_state=RANDOM_SEED)),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=250,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    start = time.perf_counter()
    model.fit(x_train, y_train)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(x_test)
    inference_time_ms = ((time.perf_counter() - start) / len(x_test)) * 1000

    import joblib

    joblib.dump(model, MODELS_DIR / "random_forest.joblib")
    return _classification_metrics(
        "Random Forest",
        y_test,
        y_pred,
        training_time,
        inference_time_ms,
        {"feature_size": feature_size, "pca_components": model.named_steps["pca"].n_components_},
    )


def _torch_model(model_key: str):
    import torch
    from torchvision import models

    weights_map = {
        "resnet18": models.ResNet18_Weights.DEFAULT,
        "resnet50": models.ResNet50_Weights.DEFAULT,
        "efficientnet": models.EfficientNet_B0_Weights.DEFAULT,
    }
    builders: dict[str, Callable] = {
        "resnet18": models.resnet18,
        "resnet50": models.resnet50,
        "efficientnet": models.efficientnet_b0,
    }
    weights = weights_map[model_key]
    model = builders[model_key](weights=weights)
    if model_key.startswith("resnet"):
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    else:
        model.classifier[1] = torch.nn.Linear(
            model.classifier[1].in_features, len(CLASS_NAMES)
        )
    return torch, weights, model


def train_torch_model(
    model_key: str,
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
) -> dict:
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import transforms

    torch, weights, model = _torch_model(model_key)
    samples = [(path, label) for path, label, _ in iter_image_paths()]
    labels = np.array([label for _, label in samples])
    train_indices, test_indices = train_test_split(
        np.arange(len(labels)),
        test_size=0.2,
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    mean = weights.transforms().mean
    std = weights.transforms().std
    train_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    train_samples = [samples[index] for index in train_indices]
    test_samples = [samples[index] for index in test_indices]
    train_dataset = LULCImageDataset(transform=train_transform, samples=train_samples)
    test_dataset = LULCImageDataset(transform=test_transform, samples=test_samples)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
    )

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = model.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    history = {"loss": [], "accuracy": []}

    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * targets.size(0)
            correct += int((outputs.argmax(1) == targets).sum().item())
            total += targets.size(0)
        history["loss"].append(running_loss / total)
        history["accuracy"].append(correct / total)
        scheduler.step()
    training_time = time.perf_counter() - start

    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    start = time.perf_counter()
    with torch.no_grad():
        for images, targets in test_loader:
            outputs = model(images.to(device))
            y_pred.extend(outputs.argmax(1).cpu().numpy().tolist())
            y_true.extend(targets.numpy().tolist())
    inference_time_ms = ((time.perf_counter() - start) / len(y_true)) * 1000

    model_name = {
        "resnet18": "ResNet18",
        "resnet50": "ResNet50",
        "efficientnet": "EfficientNet-B0",
    }[model_key]
    torch.save(
        {
            "model_key": model_key,
            "class_names": CLASS_NAMES,
            "state_dict": model.cpu().state_dict(),
        },
        MODELS_DIR / f"{model_key}.pt",
    )
    return _classification_metrics(
        model_name,
        np.asarray(y_true),
        np.asarray(y_pred),
        training_time,
        inference_time_ms,
        {
            "history": history,
            "device": str(device),
            "epochs": epochs,
            "learning_rate": learning_rate,
            "augmentation": "flip_rotation_colorjitter",
            "class_mapping": {str(index): name for index, name in enumerate(CLASS_NAMES)},
        },
    )


def evaluate_torch_checkpoint(
    model_key: str = "efficientnet", batch_size: int = 32
) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from model_registry import extract_state_dict
    from model_registry import MODEL_OUTPUT_TO_DATASET_LABEL

    torch, weights, model = _torch_model(model_key)
    checkpoint_path = MODELS_DIR / f"{model_key}.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(extract_state_dict(payload))

    samples = [(path, label) for path, label, _ in iter_image_paths()]
    labels = np.array([label for _, label in samples])
    _, test_indices = train_test_split(
        np.arange(len(labels)),
        test_size=0.2,
        stratify=labels,
        random_state=RANDOM_SEED,
    )
    test_transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ]
    )
    test_samples = [samples[index] for index in test_indices]
    test_dataset = LULCImageDataset(transform=test_transform, samples=test_samples)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = model.to(device)
    model.eval()

    y_true: list[int] = []
    y_pred: list[int] = []
    start = time.perf_counter()
    with torch.no_grad():
        for images, targets in test_loader:
            outputs = model(images.to(device))
            raw_predictions = outputs.argmax(1).cpu().numpy().tolist()
            y_pred.extend(MODEL_OUTPUT_TO_DATASET_LABEL[index] for index in raw_predictions)
            y_true.extend(targets.numpy().tolist())
    inference_time_ms = ((time.perf_counter() - start) / len(y_true)) * 1000
    model_name = {
        "resnet18": "ResNet18",
        "resnet50": "ResNet50",
        "efficientnet": "EfficientNet-B0",
    }[model_key]
    return _classification_metrics(
        model_name,
        np.asarray(y_true),
        np.asarray(y_pred),
        training_time=0.0,
        inference_time_ms=inference_time_ms,
        extra={
            "checkpoint_source": "uploaded",
            "device": str(device),
            "evaluation_split": "stratified_20_percent",
            "class_mapping": {str(index): name for index, name in enumerate(CLASS_NAMES)},
        },
    )


def segmentation_placeholder_metrics() -> dict:
    return {
        "model": "U-Net",
        "status": "extension_placeholder",
        "message": "Segmentation requires pixel-level image-mask pairs. No masks are present in the current ImageFolder dataset.",
        "iou": None,
        "dice_score": None,
        "pixel_accuracy": None,
    }
