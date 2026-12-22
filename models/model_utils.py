"""Classical Machine Learning pipeline builders and joblib checkpoint utilities.

Pure non-deep-learning models trained on Digital Image Processing (DIP) features:
  - Support Vector Machine (SVM) with RBF kernel (+ StandardScaler + PCA)
  - Random Forest Classifier (+ StandardScaler, balanced subsample weights)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CLASS_MAP_PATH, RANDOM_SEED


def build_ml_pipeline(
    model_key: str,
    n_train_samples: int | None = None,
    n_features: int | None = None,
    use_class_weights: bool = True,
    seed: int = RANDOM_SEED,
    params: dict[str, Any] | None = None,
) -> Pipeline:
    """Create a leak-free scikit-learn Pipeline (scaling/PCA fit only on training data)."""
    p = params or {}
    key = model_key.lower()

    if key == "svm_rbf":
        c_val = float(p.get("C", 3.0))
        gamma = p.get("gamma", "scale")
        # Cap PCA components safely for small sample counts or high-dim HOG vectors
        use_pca = bool(p.get("use_pca", True))
        steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
        if use_pca:
            requested = int(p.get("pca_components", 120))
            max_allowed = 120
            if n_train_samples is not None and n_features is not None:
                max_allowed = max(2, min(requested, n_train_samples - 2, n_features))
            else:
                max_allowed = max(2, requested)
            steps.append(("pca", PCA(n_components=max_allowed, random_state=seed)))
        steps.append((
            "clf",
            SVC(
                C=c_val,
                kernel="rbf",
                gamma=gamma,
                probability=True,
                class_weight="balanced" if use_class_weights else None,
                random_state=seed,
            ),
        ))
        return Pipeline(steps)

    if key == "random_forest":
        n_estimators = int(p.get("n_estimators", 300))
        max_depth = p.get("max_depth", None)
        min_samples_leaf = int(p.get("min_samples_leaf", 2))
        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    max_features="sqrt",
                    class_weight="balanced_subsample" if use_class_weights else None,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ])

    raise ValueError(f"Unsupported classical model key: '{model_key}'. Use 'svm_rbf' or 'random_forest'.")


def save_class_map(classes: list[str], path: Path = CLASS_MAP_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": classes,
        "num_classes": len(classes),
        "class_to_idx": {c: i for i, c in enumerate(classes)},
        "idx_to_class": {str(i): c for i, c in enumerate(classes)},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def get_class_map(path: Path = CLASS_MAP_PATH) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_model_bundle(
    pipeline: Pipeline,
    model_key: str,
    classes: list[str],
    img_size: int,
    include_hog: bool,
    feature_names: list[str],
    save_path: Path,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist trained scikit-learn Pipeline plus feature metadata using joblib."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_key": model_key,
        "classes": classes,
        "num_classes": len(classes),
        "img_size": int(img_size),
        "include_hog": bool(include_hog),
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "pipeline": pipeline,
        "extra": extra or {},
    }
    joblib.dump(bundle, save_path, compress=3)


def load_model_bundle(model_path: Path) -> dict[str, Any]:
    return joblib.load(model_path)
