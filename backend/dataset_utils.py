"""Dataset helpers for the Pan-India LULC image chips."""

from __future__ import annotations

import base64
import json
import random
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable

from PIL import Image

from config import CLASS_NAMES, DATASET_DIR, IMAGE_SIZE, RESULTS_DIR, TRAIN_SPLIT


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def image_paths_for_class(class_name: str) -> list[Path]:
    class_dir = DATASET_DIR / class_name
    if not class_dir.exists():
        return []
    return sorted(
        path
        for path in class_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def count_images() -> dict[str, int]:
    return {class_name: len(image_paths_for_class(class_name)) for class_name in CLASS_NAMES}


def iter_image_paths() -> Iterable[tuple[Path, int, str]]:
    for label, class_name in enumerate(CLASS_NAMES):
        for image_path in image_paths_for_class(class_name):
            yield image_path, label, class_name


def validate_dataset() -> dict[str, object]:
    invalid: list[dict[str, str]] = []
    valid_counts: Counter[str] = Counter()
    for image_path, _, class_name in iter_image_paths():
        try:
            with Image.open(image_path) as image:
                image.load()
                if image.mode == "RGB" and image.size == (IMAGE_SIZE, IMAGE_SIZE):
                    valid_counts[class_name] += 1
                else:
                    invalid.append(
                        {
                            "path": str(image_path),
                            "reason": f"{image.mode}:{image.size}",
                        }
                    )
        except Exception as exc:
            invalid.append({"path": str(image_path), "reason": str(exc)})

    return {"valid_counts": dict(valid_counts), "invalid": invalid}


def encode_sample(path: Path) -> str:
    with path.open("rb") as handle:
        encoded = base64.b64encode(handle.read()).decode("ascii")
    return f"data:image/{path.suffix.lstrip('.').lower()};base64,{encoded}"


def sample_images_per_class(limit: int = 4) -> dict[str, list[dict[str, str]]]:
    random.seed(7)
    samples: dict[str, list[dict[str, str]]] = {}
    for class_name in CLASS_NAMES:
        paths = image_paths_for_class(class_name)
        selected = random.sample(paths, min(limit, len(paths))) if paths else []
        samples[class_name] = [
            {"filename": path.name, "image": encode_sample(path)} for path in selected
        ]
    return samples


def train_test_split_summary() -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for class_name, count in count_images().items():
        train_count = int(count * TRAIN_SPLIT)
        summary[class_name] = {"train": train_count, "test": count - train_count}
    return summary


def dataset_summary() -> dict[str, object]:
    class_counts = count_images()
    total = sum(class_counts.values())
    balance_status = "balanced" if len(set(class_counts.values())) == 1 else "imbalanced"
    return {
        "total_images": total,
        "class_count": len(CLASS_NAMES),
        "classes": CLASS_NAMES,
        "class_distribution": class_counts,
        "sample_images": sample_images_per_class(),
        "train_test_split": train_test_split_summary(),
        "balance_status": balance_status,
        "dataset_path": str(DATASET_DIR),
    }


def ensure_results_assets() -> None:
    source_chart = DATASET_DIR / "class_distribution.png"
    target_chart = RESULTS_DIR / "class_distribution.png"
    if source_chart.exists() and not target_chart.exists():
        shutil.copy2(source_chart, target_chart)


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path: Path, default: dict | None = None) -> dict:
    if not path.exists():
        return default or {}
    with path.open() as handle:
        return json.load(handle)
