"""FastAPI app for GeoVision AI."""

from __future__ import annotations

import requests

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from dataset_utils import dataset_summary, ensure_results_assets, load_json, validate_dataset
from explain import explain_prediction
from gradcam import generate_gradcam
from location_inference import predict_location as predict_location_from_coordinates
from model_registry import model_status, save_uploaded_primary_model
from predict import predict_image
from simulation import simulate_transition
from train_models import (
    METRICS_PATH,
    evaluate_torch_checkpoint,
    train_random_forest,
    train_torch_model,
)
from unet_segmentation import load_unet_metrics, segment_with_unet, segmentation_dataset_summary, train_unet_4class


app = FastAPI(title="GeoVision AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LocationPredictionRequest(BaseModel):
    latitude: float
    longitude: float
    model: str = "efficientnet"


@app.on_event("startup")
def startup() -> None:
    ensure_results_assets()


@app.get("/")
def root() -> dict:
    return {
        "name": "GeoVision AI",
        "description": "Explainable deep learning framework for Pan-India LULC classification.",
    }


@app.get("/dataset/summary")
def get_dataset_summary() -> dict:
    return dataset_summary()


@app.get("/dataset/validate")
def get_dataset_validation() -> dict:
    return validate_dataset()


@app.post("/train/random-forest")
def train_rf(max_per_class: int = 1000, feature_size: int = 64) -> dict:
    return train_random_forest(max_per_class=max_per_class, feature_size=feature_size)


@app.post("/train/resnet18")
def train_resnet18(
    epochs: int = 10, batch_size: int = 32, learning_rate: float = 1e-4
) -> dict:
    return train_torch_model(
        "resnet18", epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
    )


@app.post("/train/resnet50")
def train_resnet50(epochs: int = 3, batch_size: int = 32) -> dict:
    return train_torch_model("resnet50", epochs=epochs, batch_size=batch_size)


@app.post("/train/efficientnet")
def train_efficientnet(epochs: int = 3, batch_size: int = 32) -> dict:
    return train_torch_model("efficientnet", epochs=epochs, batch_size=batch_size)


@app.post("/train/unet")
def train_unet(epochs: int = 5, batch_size: int = 8, learning_rate: float = 1e-3) -> dict:
    return train_unet_4class(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
    )


@app.get("/metrics")
def metrics() -> dict:
    stored = load_json(METRICS_PATH, {})
    trained_models = [
        metrics
        for metrics in stored.values()
        if isinstance(metrics, dict) and metrics.get("f1_score") is not None
    ]
    if trained_models:
        stored["best_model"] = max(
            trained_models,
            key=lambda item: (
                item.get("f1_score", 0),
                item.get("accuracy", 0),
                -item.get("inference_time_ms", 10**9),
            ),
        )
    stored["unet"] = load_unet_metrics()
    return stored


@app.get("/segmentation/status")
def segmentation_status() -> dict:
    return {
        "dataset": segmentation_dataset_summary(),
        "model": load_unet_metrics(),
    }


@app.get("/model/status")
def get_model_status() -> dict:
    return model_status()


@app.post("/model/upload-primary")
async def upload_primary_model(file: UploadFile = File(...)) -> dict:
    try:
        return save_uploaded_primary_model(file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/model/evaluate-primary")
def evaluate_primary_model() -> dict:
    return evaluate_torch_checkpoint("efficientnet")


@app.post("/model/upload-resnet18")
async def upload_resnet18_compat(file: UploadFile = File(...)) -> dict:
    return await upload_primary_model(file)


@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str = Form("efficientnet")) -> dict:
    content = await file.read()
    return predict_image(content, model_name=model)


@app.post("/predict-location")
def predict_location(payload: LocationPredictionRequest) -> dict:
    try:
        return predict_location_from_coordinates(
            latitude=payload.latitude,
            longitude=payload.longitude,
            model_name=payload.model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Earth Engine download failed: {exc}") from exc


@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...), model: str = Form("efficientnet")) -> dict:
    content = await file.read()
    return generate_gradcam(content, model_name=model)


@app.post("/segment")
async def segment(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    try:
        return segment_with_unet(content)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/explain")
def explain(payload: dict) -> dict:
    return explain_prediction(payload)


@app.post("/scenario-simulation")
async def scenario_simulation(
    file: UploadFile = File(...),
    urban_growth_percentage: float = Form(20),
    vegetation_reduction_percentage: float = Form(15),
) -> dict:
    content = await file.read()
    return simulate_transition(
        content,
        urban_growth_percent=urban_growth_percentage,
        vegetation_reduction_percent=vegetation_reduction_percentage,
    )
