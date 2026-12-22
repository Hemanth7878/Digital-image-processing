"""High-level classification service connecting Streamlit UI to classical ML models."""
from __future__ import annotations

from typing import Any

import numpy as np

from config import DEFAULT_MODEL_SPECS
from models.predict import list_available_models, predict_image
from modules.evaluation import load_json_if_exists


def get_model_registry_status() -> list[dict[str, Any]]:
    """Summarize availability and saved metrics for each configured classical ML model."""
    rows = []
    for display_name, spec in DEFAULT_MODEL_SPECS.items():
        exists = spec["model_path"].exists()
        size_mb = round(spec["model_path"].stat().st_size / (1024 * 1024), 2) if exists else None
        metrics = load_json_if_exists(spec["metrics_path"])
        tm = metrics.get("test_metrics", {}) if metrics else {}
        rows.append({
            "Model": display_name,
            "Key": spec["key"],
            "Trained": exists,
            "Input Size": f"{spec['img_size']}×{spec['img_size']}",
            "Model Size (MB)": size_mb,
            "CV Acc (%)": round(metrics["cv_accuracy_mean"] * 100, 2) if metrics and metrics.get("cv_accuracy_mean") is not None else None,
            "Test Accuracy (%)": round(tm["accuracy"] * 100, 2) if tm.get("accuracy") is not None else None,
            "Weighted F1 (%)": round(tm["f1_weighted"] * 100, 2) if tm.get("f1_weighted") is not None else None,
            "Description": spec["description"],
        })
    return rows


def get_all_loaded_metrics() -> dict[str, dict[str, Any]]:
    """Return saved evaluation JSON payloads for all trained models."""
    out: dict[str, dict[str, Any]] = {}
    for display_name, spec in DEFAULT_MODEL_SPECS.items():
        data = load_json_if_exists(spec["metrics_path"])
        if data:
            out[display_name] = data
    return out


def get_model_cv_summary(model_name: str) -> dict[str, Any] | None:
    spec = DEFAULT_MODEL_SPECS.get(model_name)
    if not spec:
        return None
    return load_json_if_exists(spec["history_path"])


def classify_xray(rgb_image: np.ndarray, model_name: str) -> dict[str, Any]:
    """Run classical DIP + ML fracture prediction with graceful validation."""
    available = list_available_models()
    if model_name not in available:
        raise FileNotFoundError(
            f"'{model_name}' has not been trained yet. Open 'Model Training' or run models/train_model.py."
        )
    return predict_image(rgb_image=rgb_image, model_name=model_name)
