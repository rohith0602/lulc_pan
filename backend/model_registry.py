"""Model checkpoint registry and upload helpers."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import UploadFile

from config import CLASS_NAMES, MODELS_DIR


PRIMARY_MODEL_KEY = "efficientnet"
PRIMARY_MODEL_NAME = "EfficientNet-B0"
PRIMARY_MODEL_PATH = MODELS_DIR / "efficientnet.pt"
MODEL_OUTPUT_CLASS_ORDER = [
    "Bareland",
    "Builtup",
    "Cropland",
    "Forest",
    "Water",
    "Wetland_Grassland",
]
MODEL_OUTPUT_TO_DATASET_LABEL = [
    CLASS_NAMES.index(class_name) for class_name in MODEL_OUTPUT_CLASS_ORDER
]


def model_status() -> dict:
    exists = PRIMARY_MODEL_PATH.exists()
    return {
        "primary_model": PRIMARY_MODEL_NAME,
        "model_key": PRIMARY_MODEL_KEY,
        "checkpoint_expected_path": str(PRIMARY_MODEL_PATH),
        "checkpoint_exists": exists,
        "checkpoint_size_mb": round(PRIMARY_MODEL_PATH.stat().st_size / (1024 * 1024), 2)
        if exists
        else 0,
        "classes": CLASS_NAMES,
        "model_output_class_order": MODEL_OUTPUT_CLASS_ORDER,
        "dataset_class_order": CLASS_NAMES,
        "ready_for_prediction": exists,
        "note": (
            "Upload or place a trained EfficientNet-B0 .pth/.pt checkpoint here before final prediction and Grad-CAM."
            if not exists
            else "EfficientNet-B0 checkpoint is available for prediction and Grad-CAM."
        ),
    }


def save_uploaded_primary_model(upload: UploadFile) -> dict:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in {".pt", ".pth"}:
        raise ValueError("Upload a PyTorch checkpoint file ending in .pt or .pth")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with PRIMARY_MODEL_PATH.open("wb") as destination:
        shutil.copyfileobj(upload.file, destination)
    return model_status()


def extract_state_dict(payload):
    if isinstance(payload, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = payload.get(key)
            if isinstance(value, dict):
                return normalize_state_dict(value)
        if payload and all(hasattr(value, "shape") for value in payload.values()):
            return normalize_state_dict(payload)
    return payload


def normalize_state_dict(state_dict: dict) -> dict:
    normalized = {}
    for key, value in state_dict.items():
        clean_key = key.removeprefix("module.")
        normalized[clean_key] = value
    return normalized
