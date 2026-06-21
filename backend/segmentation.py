"""Lightweight segmentation-style visualization for classification chips.

This is not a trained U-Net. It creates a deterministic pseudo-mask from RGB
color and texture rules so the dashboard can demonstrate the segmentation
extension workflow until pixel-level mask data is available.
"""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from config import CLASS_NAMES
from predict import read_upload_image


PALETTE = {
    "Builtup": np.array([220, 80, 70], dtype=np.uint8),
    "Cropland": np.array([232, 176, 64], dtype=np.uint8),
    "Forest": np.array([35, 142, 82], dtype=np.uint8),
    "Water": np.array([42, 125, 225], dtype=np.uint8),
    "Bareland": np.array([185, 155, 112], dtype=np.uint8),
    "Wetland_Grassland": np.array([105, 190, 120], dtype=np.uint8),
}


def _encode_png(array: np.ndarray) -> str:
    image = Image.fromarray(array.astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def pseudo_segment(content: bytes) -> dict:
    image = read_upload_image(content)
    rgb = np.asarray(image).astype(np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    hue = hsv[..., 0]
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    red = rgb[..., 0].astype(np.float32)
    green = rgb[..., 1].astype(np.float32)
    blue = rgb[..., 2].astype(np.float32)

    water = (blue > green * 1.03) & (blue > red * 1.08) & (value < 185)
    forest = (hue >= 38) & (hue <= 88) & (saturation > 45) & (green > red * 1.05)
    cropland = (hue >= 18) & (hue < 42) & (saturation > 35) & (green >= blue * 0.85)
    wetland = (hue >= 60) & (hue <= 100) & (saturation > 25) & (value < 170) & ~forest
    bareland = (saturation < 65) & (value > 95) & (red >= blue * 0.9) & (green >= blue * 0.85)

    edges = cv2.Canny(gray, 40, 110)
    builtup = ((saturation < 80) & (value > 115) & (edges > 0)) | (
        (np.abs(red - green) < 28) & (np.abs(green - blue) < 32) & (value > 120)
    )

    class_map = np.full(gray.shape, CLASS_NAMES.index("Bareland"), dtype=np.uint8)
    ordered_masks = [
        ("Water", water),
        ("Forest", forest),
        ("Cropland", cropland),
        ("Wetland_Grassland", wetland),
        ("Builtup", builtup),
        ("Bareland", bareland),
    ]
    kernel = np.ones((3, 3), np.uint8)
    for class_name, mask in ordered_masks:
        clean = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
        class_map[clean] = CLASS_NAMES.index(class_name)

    mask_rgb = np.zeros_like(rgb)
    distribution = []
    total_pixels = class_map.size
    for index, class_name in enumerate(CLASS_NAMES):
        pixels = int(np.sum(class_map == index))
        mask_rgb[class_map == index] = PALETTE[class_name]
        distribution.append(
            {
                "class_name": class_name,
                "pixels": pixels,
                "percentage": round((pixels / total_pixels) * 100, 2),
                "color": "#%02x%02x%02x" % tuple(PALETTE[class_name]),
            }
        )

    overlay = cv2.addWeighted(rgb, 0.58, mask_rgb, 0.42, 0)
    return {
        "original": _encode_png(rgb),
        "mask": _encode_png(mask_rgb),
        "overlay": _encode_png(overlay),
        "class_distribution": distribution,
        "note": "Pseudo-segmentation only: a trained U-Net requires pixel-level image-mask pairs.",
    }
