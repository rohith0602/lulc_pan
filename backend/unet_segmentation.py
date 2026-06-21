"""4-class U-Net training and inference for Sentinel-2 segmentation chips."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from config import IMAGE_SIZE, MODELS_DIR, REPO_ROOT, RESULTS_DIR, RANDOM_SEED
from predict import read_upload_image


SEG_CLASS_NAMES = ["Builtup", "Cropland", "Forest", "Water"]
SEG_PALETTE = np.array(
    [
        [220, 80, 70],
        [232, 176, 64],
        [35, 142, 82],
        [42, 125, 225],
    ],
    dtype=np.uint8,
)
IGNORE_INDEX = 255
SEGMENTATION_DIR = REPO_ROOT / "segmentation_4class"
SEGMENTATION_IMAGES_DIR = SEGMENTATION_DIR / "images"
SEGMENTATION_MASKS_DIR = SEGMENTATION_DIR / "masks"
UNET_CHECKPOINT_PATH = MODELS_DIR / "unet_4class.pt"
UNET_METRICS_PATH = RESULTS_DIR / "unet_4class_metrics.json"
_UNET_CACHE = None


def _encode_png(array: np.ndarray) -> str:
    image = Image.fromarray(array.astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def device_name(torch) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def segmentation_dataset_summary() -> dict:
    counts = {class_name: 0 for class_name in SEG_CLASS_NAMES}
    for image_path in SEGMENTATION_IMAGES_DIR.glob("*.png"):
        class_name = image_path.name.split("_", 1)[0]
        if class_name in counts and (SEGMENTATION_MASKS_DIR / image_path.name).exists():
            counts[class_name] += 1
    return {
        "dataset_dir": str(SEGMENTATION_DIR),
        "total_pairs": sum(counts.values()),
        "class_counts": counts,
        "target_per_class": 500,
        "ready": all(count >= 500 for count in counts.values()),
    }


class DoubleConv:
    def __new__(cls, in_channels: int, out_channels: int):
        import torch

        return torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace=True),
            torch.nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_channels),
            torch.nn.ReLU(inplace=True),
        )


class UNet4Class:
    def __new__(cls, num_classes: int = 4, base_channels: int = 16):
        import torch

        class _UNet(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                channels = base_channels
                self.down1 = DoubleConv(3, channels)
                self.pool1 = torch.nn.MaxPool2d(2)
                self.down2 = DoubleConv(channels, channels * 2)
                self.pool2 = torch.nn.MaxPool2d(2)
                self.down3 = DoubleConv(channels * 2, channels * 4)
                self.pool3 = torch.nn.MaxPool2d(2)
                self.bridge = DoubleConv(channels * 4, channels * 8)
                self.up3 = torch.nn.ConvTranspose2d(channels * 8, channels * 4, 2, 2)
                self.conv3 = DoubleConv(channels * 8, channels * 4)
                self.up2 = torch.nn.ConvTranspose2d(channels * 4, channels * 2, 2, 2)
                self.conv2 = DoubleConv(channels * 4, channels * 2)
                self.up1 = torch.nn.ConvTranspose2d(channels * 2, channels, 2, 2)
                self.conv1 = DoubleConv(channels * 2, channels)
                self.out = torch.nn.Conv2d(channels, num_classes, kernel_size=1)

            def forward(self, x):
                d1 = self.down1(x)
                d2 = self.down2(self.pool1(d1))
                d3 = self.down3(self.pool2(d2))
                bridge = self.bridge(self.pool3(d3))
                x = self.up3(bridge)
                x = self.conv3(torch.cat([x, d3], dim=1))
                x = self.up2(x)
                x = self.conv2(torch.cat([x, d2], dim=1))
                x = self.up1(x)
                x = self.conv1(torch.cat([x, d1], dim=1))
                return self.out(x)

        return _UNet()


class SegmentationDataset:
    def __init__(self, samples: list[Path], augment: bool = False) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        import torch

        image_path = self.samples[index]
        mask_path = SEGMENTATION_MASKS_DIR / image_path.name
        with Image.open(image_path) as image:
            rgb = np.asarray(image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.float32) / 255.0
        with Image.open(mask_path) as mask_image:
            mask = np.asarray(mask_image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST), dtype=np.uint8)

        if self.augment:
            if np.random.random() < 0.5:
                rgb = np.flip(rgb, axis=1).copy()
                mask = np.flip(mask, axis=1).copy()
            if np.random.random() < 0.5:
                rgb = np.flip(rgb, axis=0).copy()
                mask = np.flip(mask, axis=0).copy()

        image_tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy(mask.astype(np.int64))
        return image_tensor, mask_tensor


def _segmentation_samples() -> list[Path]:
    samples = []
    for image_path in sorted(SEGMENTATION_IMAGES_DIR.glob("*.png")):
        mask_path = SEGMENTATION_MASKS_DIR / image_path.name
        if mask_path.exists():
            samples.append(image_path)
    if not samples:
        raise RuntimeError(f"No segmentation image-mask pairs found in {SEGMENTATION_DIR}")
    return samples


def _segmentation_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    valid = targets != IGNORE_INDEX
    if int(valid.sum()) == 0:
        return {"pixel_accuracy": 0.0, "mean_iou": 0.0, "mean_dice": 0.0, "class_metrics": []}

    predictions = predictions[valid]
    targets = targets[valid]
    pixel_accuracy = float(np.mean(predictions == targets))
    class_metrics = []
    ious = []
    dices = []
    for class_index, class_name in enumerate(SEG_CLASS_NAMES):
        pred_mask = predictions == class_index
        target_mask = targets == class_index
        intersection = int(np.logical_and(pred_mask, target_mask).sum())
        union = int(np.logical_or(pred_mask, target_mask).sum())
        pred_total = int(pred_mask.sum())
        target_total = int(target_mask.sum())
        iou = float(intersection / union) if union else 1.0
        dice = float((2 * intersection) / (pred_total + target_total)) if (pred_total + target_total) else 1.0
        ious.append(iou)
        dices.append(dice)
        class_metrics.append(
            {
                "class_name": class_name,
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "target_pixels": target_total,
                "predicted_pixels": pred_total,
            }
        )
    return {
        "pixel_accuracy": round(pixel_accuracy, 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "class_metrics": class_metrics,
    }


def load_unet_metrics() -> dict:
    if UNET_METRICS_PATH.exists():
        return json.loads(UNET_METRICS_PATH.read_text())
    return {
        "model": "U-Net 4-class",
        "status": "not_trained",
        "checkpoint_path": str(UNET_CHECKPOINT_PATH),
        "dataset": segmentation_dataset_summary(),
    }


def train_unet_4class(epochs: int = 5, batch_size: int = 8, learning_rate: float = 1e-3) -> dict:
    import torch
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader

    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    samples = _segmentation_samples()
    train_samples, val_samples = train_test_split(
        samples,
        test_size=0.2,
        random_state=RANDOM_SEED,
        shuffle=True,
    )
    train_loader = DataLoader(
        SegmentationDataset(train_samples, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SegmentationDataset(val_samples, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    device = torch.device(device_name(torch))
    model = UNet4Class(num_classes=len(SEG_CLASS_NAMES)).to(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    history = {"train_loss": [], "val_pixel_accuracy": [], "val_mean_iou": [], "val_mean_dice": []}
    best_iou = -1.0
    best_state = None

    start = time.perf_counter()
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)
            seen += images.size(0)
        scheduler.step()

        metrics = evaluate_unet_model(model, val_loader, device)
        history["train_loss"].append(round(running_loss / max(1, seen), 4))
        history["val_pixel_accuracy"].append(metrics["pixel_accuracy"])
        history["val_mean_iou"].append(metrics["mean_iou"])
        history["val_mean_dice"].append(metrics["mean_dice"])
        if metrics["mean_iou"] > best_iou:
            best_iou = metrics["mean_iou"]
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}

    training_time = time.perf_counter() - start
    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate_unet_model(model, val_loader, device)
    torch.save(
        {
            "model_key": "unet_4class",
            "class_names": SEG_CLASS_NAMES,
            "ignore_index": IGNORE_INDEX,
            "image_size": IMAGE_SIZE,
            "state_dict": model.cpu().state_dict(),
        },
        UNET_CHECKPOINT_PATH,
    )
    result = {
        "model": "U-Net 4-class",
        "status": "trained",
        "checkpoint_path": str(UNET_CHECKPOINT_PATH),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "device": str(device),
        "training_time_sec": round(training_time, 3),
        "train_pairs": len(train_samples),
        "validation_pairs": len(val_samples),
        "history": history,
        "dataset": segmentation_dataset_summary(),
        **final_metrics,
    }
    UNET_METRICS_PATH.write_text(json.dumps(result, indent=2))
    return result


def evaluate_unet_model(model, loader, device) -> dict:
    import torch

    model.eval()
    all_predictions = []
    all_targets = []
    start = time.perf_counter()
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
            all_predictions.append(predictions)
            all_targets.append(masks.numpy().astype(np.uint8))
    inference_time_ms = ((time.perf_counter() - start) / max(1, len(loader.dataset))) * 1000
    metrics = _segmentation_metrics(np.concatenate(all_predictions), np.concatenate(all_targets))
    metrics["inference_time_ms"] = round(inference_time_ms, 3)
    return metrics


def _load_trained_unet():
    import torch

    global _UNET_CACHE
    if _UNET_CACHE is not None:
        return _UNET_CACHE
    if not UNET_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing U-Net checkpoint: {UNET_CHECKPOINT_PATH}")
    checkpoint = torch.load(UNET_CHECKPOINT_PATH, map_location="cpu")
    model = UNet4Class(num_classes=len(SEG_CLASS_NAMES))
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(device_name(torch))
    model.to(device)
    model.eval()
    _UNET_CACHE = (torch, model, device)
    return _UNET_CACHE


def segment_with_unet(content: bytes) -> dict:
    import torch

    torch, model, device = _load_trained_unet()
    image = read_upload_image(content)
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    rgb = np.asarray(image, dtype=np.uint8)
    tensor = torch.from_numpy((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)
        prediction = probabilities.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        confidence = probabilities.max(dim=1).values[0].cpu().numpy()
    inference_time_ms = (time.perf_counter() - start) * 1000

    mask_rgb = SEG_PALETTE[prediction]
    overlay = (rgb.astype(np.float32) * 0.58 + mask_rgb.astype(np.float32) * 0.42).astype(np.uint8)
    total_pixels = prediction.size
    distribution = []
    for index, class_name in enumerate(SEG_CLASS_NAMES):
        pixels = int(np.sum(prediction == index))
        distribution.append(
            {
                "class_name": class_name,
                "pixels": pixels,
                "percentage": round((pixels / total_pixels) * 100, 2),
                "color": "#%02x%02x%02x" % tuple(SEG_PALETTE[index]),
            }
        )

    return {
        "status": "trained",
        "model": "U-Net 4-class",
        "original": _encode_png(rgb),
        "mask": _encode_png(mask_rgb),
        "overlay": _encode_png(overlay),
        "class_distribution": distribution,
        "mean_confidence": round(float(np.mean(confidence)), 4),
        "inference_time_ms": round(inference_time_ms, 3),
        "metrics": load_unet_metrics(),
        "note": "U-Net segmentation output. Mask classes: Builtup, Cropland, Forest, Water.",
    }
