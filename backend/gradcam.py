"""Grad-CAM generation for trained CNN checkpoints."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from config import CLASS_NAMES, IMAGE_SIZE, MODELS_DIR
from model_registry import MODEL_OUTPUT_TO_DATASET_LABEL, extract_state_dict
from predict import read_upload_image


def _encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def fallback_heatmap(image: Image.Image) -> dict:
    rgb = np.asarray(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    heatmap = cv2.GaussianBlur(edges, (31, 31), 0)
    heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.65, colored, 0.35, 0)
    heatmap_image = Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))
    overlay_image = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    return {
        "original": _encode_png(image),
        "heatmap": _encode_png(heatmap_image),
        "overlay": _encode_png(overlay_image),
        "summary": "Fallback saliency highlights strong edges and high-contrast texture. Train a CNN checkpoint for true Grad-CAM.",
    }


def generate_gradcam(content: bytes, model_name: str = "efficientnet") -> dict:
    image = read_upload_image(content)
    model_key = model_name.lower()
    if model_key in {"random-forest", "random_forest", "rf"}:
        result = fallback_heatmap(image)
        result["model"] = "random-forest"
        result["summary"] = (
            "Random Forest does not have convolutional feature maps, so this view uses "
            "edge-based visual saliency instead of true Grad-CAM."
        )
        return result

    checkpoint = MODELS_DIR / f"{model_key}.pt"
    if not checkpoint.exists():
        return fallback_heatmap(image)

    import torch
    from torchvision import models, transforms

    model, weights, target_layer = build_gradcam_model(model_key, torch, models)
    payload = torch.load(checkpoint, map_location="cpu")
    model.load_state_dict(extract_state_dict(payload))
    model.eval()

    activations = []
    gradients = []

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    transform = transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
        ]
    )
    tensor = transform(image).unsqueeze(0)
    model.zero_grad(set_to_none=True)
    output = model(tensor)
    probabilities = torch.softmax(output, dim=1)[0]
    model_class_index = int(probabilities.argmax().item())
    dataset_class_index = MODEL_OUTPUT_TO_DATASET_LABEL[model_class_index]
    output[0, model_class_index].backward()

    forward_handle.remove()
    backward_handle.remove()

    heatmap = make_heatmap(activations[0], gradients[0], torch)
    rgb = np.asarray(image)
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(np.clip(rgb * 0.62 + colored * 0.38, 0, 255))

    return {
        "model": model_key,
        "predicted_class": CLASS_NAMES[dataset_class_index],
        "confidence": float(probabilities[model_class_index].item()),
        "original": _encode_png(image),
        "heatmap": _encode_png(Image.fromarray(colored)),
        "overlay": _encode_png(Image.fromarray(overlay)),
        "summary": (
            f"Grad-CAM highlights the image regions that most influenced the "
            f"{CLASS_NAMES[dataset_class_index]} prediction."
        ),
    }


def build_gradcam_model(model_key: str, torch, models):
    if model_key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        target_layer = model.layer4[-1].conv2
    elif model_key == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
        target_layer = model.layer4[-1].conv3
    else:
        weights = models.EfficientNet_B0_Weights.DEFAULT
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, len(CLASS_NAMES))
        target_layer = model.features[-1]
    return model, weights, target_layer


def make_heatmap(activations, gradients, torch) -> np.ndarray:
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = (weights * activations).sum(dim=1).squeeze(0)
    cam = torch.relu(cam)
    cam -= cam.min()
    max_value = cam.max()
    if float(max_value.item()) > 0:
        cam /= max_value
    heatmap = cam.cpu().numpy()
    return cv2.resize(heatmap, (IMAGE_SIZE, IMAGE_SIZE))
