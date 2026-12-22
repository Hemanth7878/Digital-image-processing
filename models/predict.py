"""Inference module for classical DIP + ML bone fracture classifiers."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from config import DEFAULT_MODEL_SPECS, FEATURE_IMAGE_SIZE
from models.model_utils import load_model_bundle
from modules.feature_extraction import extract_ml_feature_vector


def _friendly_display_label(class_name: str, num_classes: int) -> str:
    """Format binary labels cleanly while preserving actual multiclass folder names."""
    if num_classes == 2:
        low = class_name.lower()
        if "normal" in low or "healthy" in low or "non" in low or "not" in low:
            return "Normal Bone"
        if "fract" in low:
            return "Fractured Bone"
    return class_name


def list_available_models() -> dict[str, dict[str, Any]]:
    """Return mapping of classical ML models with saved .joblib checkpoints."""
    available = {}
    for display_name, spec in DEFAULT_MODEL_SPECS.items():
        if Path(spec["model_path"]).exists():
            available[display_name] = spec
    return available


def predict_image(
    rgb_image: np.ndarray,
    model_name: str,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Extract DIP features from an X-ray image and classify using the trained ML pipeline."""
    spec = DEFAULT_MODEL_SPECS.get(model_name)
    ckpt_path = Path(model_path) if model_path else (Path(spec["model_path"]) if spec else None)
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found for '{model_name}'. "
            "Please train the model in the Model Training section first."
        )

    t0 = time.perf_counter()
    bundle = load_model_bundle(ckpt_path)
    pipeline = bundle["pipeline"]
    classes: list[str] = bundle["classes"]
    img_size = int(bundle.get("img_size", FEATURE_IMAGE_SIZE))
    include_hog = bool(bundle.get("include_hog", True))

    vec, _ = extract_ml_feature_vector(rgb_image, img_size=img_size, include_hog=include_hog)
    X = vec.reshape(1, -1)
    probs = pipeline.predict_proba(X)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_raw = classes[top_idx]
    top_display = _friendly_display_label(top_raw, len(classes))
    confidence = float(probs[top_idx])

    ranked = [
        {
            "class_raw": classes[int(i)],
            "class_display": _friendly_display_label(classes[int(i)], len(classes)),
            "probability": float(probs[int(i)]),
            "percent": round(float(probs[int(i)]) * 100.0, 2),
        }
        for i in order
    ]

    return {
        "model_name": model_name,
        "model_key": bundle.get("model_key"),
        "model_family": "Classical DIP + ML (No Deep Learning)",
        "img_size": img_size,
        "n_features": int(X.shape[1]),
        "num_classes": len(classes),
        "predicted_class_raw": top_raw,
        "predicted_class": top_display,
        "confidence": confidence,
        "confidence_pct": round(confidence * 100.0, 2),
        "inference_time_ms": round(elapsed_ms, 2),
        "probabilities": ranked,
    }
