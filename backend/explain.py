"""Human-readable model explanation using local Ollama with fallback text."""

from __future__ import annotations

import os

import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")


def select_ollama_model() -> str:
    configured = os.getenv("OLLAMA_MODEL")
    if configured:
        return configured

    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=3)
        response.raise_for_status()
        names = [model["name"] for model in response.json().get("models", [])]
        for preferred in ("llama3.1:8b", "llama3.2", "qwen3:4b"):
            if preferred in names:
                return preferred
        if names:
            return names[0]
    except Exception:
        pass

    return DEFAULT_OLLAMA_MODEL


def rule_based_explanation(payload: dict) -> str:
    predicted = payload.get("predicted_class", "the selected class")
    confidence = float(payload.get("confidence", 0.0))
    gradcam_summary = payload.get("gradcam_summary") or "the highlighted image regions"
    if confidence >= 0.8:
        confidence_text = "The confidence is high, so the prediction is relatively stable."
    elif confidence >= 0.5:
        confidence_text = "The confidence is moderate, so nearby classes should be reviewed."
    else:
        confidence_text = "The confidence is low, so this result needs manual validation."
    return (
        f"The model predicted {predicted} with {confidence * 100:.1f}% confidence. "
        f"Grad-CAM indicates that {gradcam_summary}. {confidence_text} "
        "This explanation supports interpretation but does not replace field validation."
    )


def explain_prediction(payload: dict) -> dict:
    prompt = (
        "Write a short, evaluator-friendly land-cover classification explanation. "
        f"Prediction payload: {payload}"
    )
    try:
        response = requests.post(
            OLLAMA_URL,
            json={"model": select_ollama_model(), "prompt": prompt, "stream": False},
            timeout=60,
        )
        response.raise_for_status()
        text = response.json().get("response", "").strip()
        if text:
            return {
                "source": "ollama",
                "model": select_ollama_model(),
                "explanation": text,
            }
    except Exception:
        pass
    return {"source": "fallback", "explanation": rule_based_explanation(payload)}
