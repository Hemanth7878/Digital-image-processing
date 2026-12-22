"""Central configuration for the OrthoView DIP Bone Fracture Analysis Workstation.

Uses classical Digital Image Processing (DIP) features + classical Machine Learning
models (SVM and Random Forest) — no deep learning frameworks required.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODULES_DIR = BASE_DIR / "modules"
MODELS_DIR = BASE_DIR / "models"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
OUTPUTS_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

for _d in (SAVED_MODELS_DIR, OUTPUTS_DIR, ASSETS_DIR, SCREENSHOTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def resolve_dataset_dir() -> Path | None:
    """Automatically locate the dataset directory locally or from environment."""
    env_path = os.environ.get("BONE_FRACTURE_DATASET_DIR")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        BASE_DIR / "Dataset",
        BASE_DIR / "dataset",
        BASE_DIR.parent / "Dataset",
        BASE_DIR.parent / "dataset",
        BASE_DIR / "data",
        BASE_DIR.parent / "data",
    ])
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate.resolve()
    return None


DATASET_DIR = resolve_dataset_dir()

DATASET_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
UPLOAD_IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "bmp"]

# Classical ML Model artifacts (NO deep learning / PyTorch)
CLASS_MAP_PATH = SAVED_MODELS_DIR / "class_map.json"
SVM_MODEL_PATH = SAVED_MODELS_DIR / "svm_rbf_model.joblib"
RF_MODEL_PATH = SAVED_MODELS_DIR / "random_forest_model.joblib"
SVM_METRICS_PATH = OUTPUTS_DIR / "svm_rbf_metrics.json"
RF_METRICS_PATH = OUTPUTS_DIR / "random_forest_metrics.json"
SVM_HISTORY_PATH = OUTPUTS_DIR / "svm_rbf_learning_curve.json"
RF_HISTORY_PATH = OUTPUTS_DIR / "random_forest_learning_curve.json"
DATASET_SUMMARY_PATH = OUTPUTS_DIR / "dataset_summary.json"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.json"

FEATURE_IMAGE_SIZE = 128

DEFAULT_MODEL_SPECS = {
    "SVM (RBF Kernel)": {
        "key": "svm_rbf",
        "img_size": FEATURE_IMAGE_SIZE,
        "model_path": SVM_MODEL_PATH,
        "metrics_path": SVM_METRICS_PATH,
        "history_path": SVM_HISTORY_PATH,
        "description": (
            "Support Vector Machine (RBF kernel) over StandardScaler + PCA-120 "
            "projection of 1,615 engineered DIP descriptors."
        ),
    },
    "Random Forest Classifier": {
        "key": "random_forest",
        "img_size": FEATURE_IMAGE_SIZE,
        "model_path": RF_MODEL_PATH,
        "metrics_path": RF_METRICS_PATH,
        "history_path": RF_HISTORY_PATH,
        "description": (
            "Balanced ensemble Random Forest (300 trees) on 1,615 classical DIP "
            "descriptors with Gini feature-importance interpretability."
        ),
    },
}

RANDOM_SEED = 42

APP_TITLE = "AI Bone Fracture Detection & Classification System"
APP_SHORT_TITLE = "OrthoView DIP"
COURSE_CODE = "DSC4019 – Digital Image Processing"
MEDICAL_DISCLAIMER = (
    "This application is an academic AI research prototype and is not intended "
    "to replace professional medical diagnosis."
)

NAV_SECTIONS = [
    "Home Dashboard",
    "Dataset Overview",
    "Upload X-ray Image",
    "Image Preprocessing",
    "Image Enhancement",
    "Histogram Analysis",
    "Frequency Domain Analysis",
    "Segmentation and Edge Detection",
    "Morphological Operations",
    "Feature Extraction",
    "AI Fracture Classification",
    "Model Training",
    "Model Evaluation",
    "Results and Reports",
    "About the Project",
]
