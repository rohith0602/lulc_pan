"""Location-based LULC inference with Google Earth Engine Sentinel-2 chips."""

from __future__ import annotations

import base64
import io
from datetime import date, timedelta

import numpy as np
import requests
from PIL import Image

from config import IMAGE_SIZE
from explain import explain_prediction
from gradcam import generate_gradcam
from predict import predict_image


EE_PROJECT = "plasma-ivy-482515-f1"
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
DISCLAIMER = (
    "Prediction is generated from recent Sentinel-2 satellite imagery and may not "
    "represent real-time ground conditions."
)


def _encode_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _initialize_earth_engine():
    try:
        import ee

        ee.Initialize(project=EE_PROJECT)
        return ee
    except Exception as exc:
        raise RuntimeError(
            "Google Earth Engine is not authenticated for this backend. Run "
            "`earthengine authenticate` for the backend environment and retry."
        ) from exc


def _mask_sentinel2_clouds(image, ee):
    scl = image.select("SCL")
    clear = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return image.updateMask(clear).divide(10000).copyProperties(image, ["system:time_start"])


def _download_sentinel2_chip(latitude: float, longitude: float) -> tuple[Image.Image, bytes, dict]:
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is outside the valid coordinate range.")

    ee = _initialize_earth_engine()
    end_date = date.today()
    start_date = end_date - timedelta(days=730)
    point = ee.Geometry.Point([longitude, latitude])
    region = point.buffer(IMAGE_SIZE * 10 / 2).bounds()

    collection = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(point)
        .filterDate(start_date.isoformat(), end_date.isoformat())
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", 35))
        .map(lambda image: _mask_sentinel2_clouds(image, ee))
    )

    image_count = int(collection.size().getInfo())
    if image_count == 0:
        raise RuntimeError("No usable recent Sentinel-2 imagery was found for this location.")

    rgb = (
        collection.median()
        .select(["B4", "B3", "B2"])
        .unitScale(0.02, 0.35)
        .clamp(0, 1)
        .multiply(255)
        .toByte()
        .rename(["R", "G", "B"])
        .unmask(0)
    )
    url = rgb.getDownloadURL(
        {
            "region": region,
            "dimensions": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
            "format": "NPY",
        }
    )
    response = requests.get(url, timeout=180)
    response.raise_for_status()

    data = np.load(io.BytesIO(response.content), allow_pickle=False)
    if data.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise RuntimeError(f"Earth Engine returned an unexpected chip shape: {data.shape}.")

    array = np.stack([data["R"], data["G"], data["B"]], axis=-1).astype(np.uint8)
    if array.std() < 2 or array.mean() < 3:
        raise RuntimeError("The downloaded Sentinel-2 chip is blank or unusable.")

    image = Image.fromarray(array, mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    metadata = {
        "source": S2_COLLECTION,
        "date_start": start_date.isoformat(),
        "date_end": end_date.isoformat(),
        "chip_size": IMAGE_SIZE,
        "bands": ["B4", "B3", "B2"],
        "image_count": image_count,
        "cloud_filter_percent": 35,
    }
    return image, buffer.getvalue(), metadata


def predict_location(latitude: float, longitude: float, model_name: str = "efficientnet") -> dict:
    image, image_bytes, imagery = _download_sentinel2_chip(latitude, longitude)
    prediction = predict_image(image_bytes, model_name=model_name)
    gradcam = generate_gradcam(image_bytes, model_name=model_name)
    explanation_payload = {
        "predicted_class": prediction.get("predicted_class"),
        "confidence": prediction.get("confidence"),
        "top3": prediction.get("top3", []),
        "gradcam_summary": gradcam.get("summary"),
    }
    explanation = explain_prediction(explanation_payload)

    return {
        "latitude": latitude,
        "longitude": longitude,
        "predicted_class": prediction.get("predicted_class"),
        "predicted_label": prediction.get("predicted_label"),
        "confidence": prediction.get("confidence"),
        "top3": prediction.get("top3", []),
        "model": prediction.get("model", model_name),
        "satellite_chip": _encode_png(image),
        "gradcam_heatmap": gradcam.get("heatmap"),
        "gradcam_overlay": gradcam.get("overlay"),
        "gradcam_summary": gradcam.get("summary"),
        "explanation": explanation.get("explanation"),
        "explanation_source": explanation.get("source"),
        "imagery": imagery,
        "disclaimer": DISCLAIMER,
    }
