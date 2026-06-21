"""Shared configuration for GeoVision AI backend."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
DATASET_DIR = PROJECT_ROOT / "data" / "Indian_LULC_Dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"

CLASS_NAMES = [
    "Builtup",
    "Cropland",
    "Forest",
    "Water",
    "Bareland",
    "Wetland_Grassland",
]

CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {index: name for index, name in enumerate(CLASS_NAMES)}

IMAGE_SIZE = 224
TRAIN_SPLIT = 0.8
RANDOM_SEED = 42

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
