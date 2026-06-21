"""Prediction helpers for trained GeoVision AI models."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from config import CLASS_NAMES, IMAGE_SIZE, MODELS_DIR
from model_registry import MODEL_OUTPUT_TO_DATASET_LABEL, extract_state_dict


def read_upload_image(content: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(content)).convert("RGB")
    return image.resize((IMAGE_SIZE, IMAGE_SIZE))


def fallback_visual_prediction(image: Image.Image) -> dict:
    """Rule-based fallback used before a model has been trained."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    red, green, blue = array[..., 0].mean(), array[..., 1].mean(), array[..., 2].mean()
    brightness = array.mean()
    vegetation = green - max(red, blue)
    waterness = blue - max(red, green)
    bare = (red + green) / 2 - blue

    scores = np.array(
        [
            brightness + red * 0.25,
            green + red * 0.2,
            vegetation + green,
            waterness + blue,
            bare + brightness * 0.2,
            green * 0.8 + blue * 0.2,
        ],
        dtype=np.float32,
    )
    probabilities = np.exp(scores - scores.max())
    probabilities = probabilities / probabilities.sum()
    order = probabilities.argsort()[::-1]
    return {
        "model": "rule_based_fallback",
        "predicted_class": CLASS_NAMES[int(order[0])],
        "predicted_label": int(order[0]),
        "confidence": float(probabilities[order[0]]),
        "top3": [
            {"class_name": CLASS_NAMES[int(index)], "confidence": float(probabilities[index])}
            for index in order[:3]
        ],
        "note": "No trained model checkpoint was available; this is a fallback visual heuristic.",
    }


def predict_image(content: bytes, model_name: str = "efficientnet") -> dict:
    image = read_upload_image(content)
    model_key = model_name.lower()
    if model_key in {"random-forest", "random_forest", "rf"}:
        return predict_random_forest(image)

    checkpoint = MODELS_DIR / f"{model_name}.pt"
    if not checkpoint.exists():
        return fallback_visual_prediction(image)

    import torch
    from torchvision import models, transforms

    if model_key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    elif model_key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))

    payload = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(extract_state_dict(payload))
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ]
    )
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        raw_probabilities = torch.softmax(model(tensor), dim=1)[0].numpy()
    probabilities = np.zeros_like(raw_probabilities)
    for model_index, dataset_label in enumerate(MODEL_OUTPUT_TO_DATASET_LABEL):
        probabilities[dataset_label] = raw_probabilities[model_index]
    order = probabilities.argsort()[::-1]
    return {
        "model": model_name,
        "predicted_class": CLASS_NAMES[int(order[0])],
        "predicted_label": int(order[0]),
        "confidence": float(probabilities[order[0]]),
        "top3": [
            {"class_name": CLASS_NAMES[int(index)], "confidence": float(probabilities[index])}
            for index in order[:3]
        ],
    }


def predict_random_forest(image: Image.Image) -> dict:
    checkpoint = MODELS_DIR / "random_forest.joblib"
    if not checkpoint.exists():
        return fallback_visual_prediction(image)

    import joblib

    model = joblib.load(checkpoint)
    feature_size = getattr(model.named_steps.get("pca"), "feature_size", 64)
    image = image.resize((feature_size, feature_size))
    vector = np.asarray(image, dtype=np.float32).reshape(1, -1) / 255.0
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(vector)[0]
    else:
        label = int(model.predict(vector)[0])
        probabilities = np.zeros(len(CLASS_NAMES), dtype=np.float32)
        probabilities[label] = 1.0
    order = probabilities.argsort()[::-1]
    return {
        "model": "random-forest",
        "predicted_class": CLASS_NAMES[int(order[0])],
        "predicted_label": int(order[0]),
        "confidence": float(probabilities[order[0]]),
        "top3": [
            {"class_name": CLASS_NAMES[int(index)], "confidence": float(probabilities[index])}
            for index in order[:3]
        ],
    }
