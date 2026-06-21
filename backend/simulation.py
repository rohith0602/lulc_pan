"""Scenario-based land-cover transition simulation utilities."""

from __future__ import annotations

import base64
import io

import cv2
import numpy as np
from PIL import Image

from config import IMAGE_SIZE
from predict import read_upload_image


def _encode_png(array: np.ndarray) -> str:
    image = Image.fromarray(array.astype(np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def simulate_transition(
    content: bytes,
    urban_growth_percent: float,
    vegetation_reduction_percent: float,
) -> dict:
    image = read_upload_image(content)
    array = np.asarray(image).astype(np.float32)
    after = array.copy()

    rgb = array.astype(np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blurred_gray = cv2.GaussianBlur(gray, (7, 7), 0)

    saturation = hsv[..., 1]
    vegetation_mask = (
        (hsv[..., 0] >= 35)
        & (hsv[..., 0] <= 95)
        & (saturation > 35)
        & (array[..., 1] > array[..., 0] * 1.03)
        & (array[..., 1] > array[..., 2] * 0.95)
    )

    edge_strength = cv2.Sobel(blurred_gray, cv2.CV_32F, 1, 1, ksize=3)
    edge_strength = cv2.GaussianBlur(np.abs(edge_strength), (9, 9), 0)
    growth = np.clip(urban_growth_percent / 100.0, 0, 0.8)
    threshold = np.percentile(edge_strength, 100 - (growth * 45 + 5))
    urban_mask = (edge_strength >= threshold) & (saturation < 130)

    kernel = np.ones((5, 5), np.uint8)
    urban_mask = cv2.morphologyEx(urban_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    urban_mask = cv2.morphologyEx(urban_mask, cv2.MORPH_OPEN, kernel).astype(bool)
    vegetation_mask = cv2.morphologyEx(vegetation_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)

    after[urban_mask] = after[urban_mask] * 0.62 + np.array([170, 166, 154]) * 0.38
    reduction = np.clip(vegetation_reduction_percent / 100.0, 0, 1)
    after[vegetation_mask, 1] *= 1 - reduction * 0.45
    after[vegetation_mask, 0] += 28 * reduction
    after[vegetation_mask, 2] += 18 * reduction
    after = np.clip(after, 0, 255)

    blend = np.hstack([array.astype(np.uint8), after.astype(np.uint8)])
    return {
        "before": _encode_png(array),
        "after": _encode_png(after),
        "before_after": _encode_png(blend),
        "note": "This is a scenario-based simulation, not an actual future prediction.",
    }
