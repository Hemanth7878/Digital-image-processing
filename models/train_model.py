"""Training and unseen-test evaluation pipeline for classical DIP + ML classifiers.

NO deep learning models are used. Trains:
  - Support Vector Machine (SVM — RBF Kernel)
  - Random Forest Classifier
using Intensity + GLCM + Entropy + LBP + Edge/Gradient + 2D FFT Energy + HOG features.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from config import DEFAULT_MODEL_SPECS, FEATURE_IMAGE_SIZE, MODEL_COMPARISON_PATH, RANDOM_SEED
from models.model_utils import build_ml_pipeline, save_class_map, save_model_bundle
from modules.dataset_loader import prepare_splits
from modules.evaluation import compute_classification_metrics
from modules.feature_extraction import extract_ml_feature_vector
from modules.preprocessing import load_image_universal, pil_to_rgb_array


def extract_features_matrix(
    df: pd.DataFrame,
    img_size: int = FEATURE_IMAGE_SIZE,
    include_hog: bool = True,
    progress_cb: Callable[[int, int, str], None] | None = None,
    stage_label: str = "Extracting DIP features",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract classical DIP feature vectors for every image row in a DataFrame."""
    rows: list[np.ndarray] = []
    labels: list[int] = []
    feat_names: list[str] = []
    total = len(df)
    for idx, rec in enumerate(df.itertuples(index=False), start=1):
        try:
            pil_img = load_image_universal(rec.path)
            rgb = pil_to_rgb_array(pil_img)
            vec, names = extract_ml_feature_vector(rgb, img_size=img_size, include_hog=include_hog)
            if not feat_names:
                feat_names = names
            rows.append(vec)
            labels.append(int(rec.label))
        except Exception:
            if feat_names:
                rows.append(np.zeros(len(feat_names), dtype=np.float32))
                labels.append(int(rec.label))
        if progress_cb is not None and (idx % 25 == 0 or idx == total):
            progress_cb(idx, total, f"{stage_label}: {idx}/{total}")
    X = np.vstack(rows).astype(np.float32)
    y = np.asarray(labels, dtype=int)
    return X, y, feat_names


def _update_comparison_file() -> None:
    comparison: dict[str, Any] = {}
    for display_name, spec in DEFAULT_MODEL_SPECS.items():
        mp = spec["metrics_path"]
        if mp.exists():
            try:
                data = json.loads(mp.read_text(encoding="utf-8"))
                tm = data.get("test_metrics", {})
                dd = data.get("deduplicated_test_metrics") or {}
                comparison[display_name] = {
                    "key": spec["key"],
                    "img_size": spec["img_size"],
                    "n_features": data.get("n_features"),
                    "cv_accuracy_mean": data.get("cv_accuracy_mean"),
                    "cv_f1_weighted_mean": data.get("cv_f1_weighted_mean"),
                    "accuracy": tm.get("accuracy"),
                    "precision_weighted": tm.get("precision_weighted"),
                    "recall_weighted": tm.get("recall_weighted"),
                    "f1_weighted": tm.get("f1_weighted"),
                    "f1_macro": tm.get("f1_macro"),
                    "roc_auc_macro": tm.get("roc_auc_macro"),
                    "dedup_accuracy": dd.get("accuracy") if dd else None,
                    "dedup_f1_weighted": dd.get("f1_weighted") if dd else None,
                    "training_time_sec": data.get("training_time_sec"),
                }
            except Exception:
                continue
    MODEL_COMPARISON_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")


def train_and_evaluate(
    model_key: str = "svm_rbf",
    include_hog: bool = True,
    use_class_weights: bool = True,
    clean_conflicting_train_dups: bool = True,
    cv_folds: int = 5,
    svm_c: float = 3.0,
    pca_components: int = 120,
    rf_estimators: int = 300,
    rf_max_depth: int | None = None,
    dataset_dir: str | Path | None = None,
    cached_features: dict[str, Any] | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Train a classical ML model on DIP features, cross-validate on train, and evaluate on unseen test."""
    display_name = None
    spec = None
    for dname, sp in DEFAULT_MODEL_SPECS.items():
        if sp["key"] == model_key:
            display_name = dname
            spec = sp
            break
    if spec is None or display_name is None:
        raise ValueError(f"Unknown model_key '{model_key}'. Choose 'svm_rbf' or 'random_forest'.")

    img_size = int(spec["img_size"])
    t_start = time.perf_counter()

    if cached_features is None:
        if progress_callback:
            progress_callback(0.05, "Preparing leakage-aware dataset splits...")
        data_bundle = prepare_splits(
            dataset_dir=dataset_dir,
            val_ratio=0.2,
            clean_conflicting_train_dups=clean_conflicting_train_dups,
            seed=seed,
        )
        classes: list[str] = data_bundle["classes"]
        # Combine train+val back into full training pool for StratifiedGroupKFold CV + final fit.
        # Unseen test_df is NEVER touched during scaling, PCA, CV, or model fitting!
        train_pool_df = pd.concat([data_bundle["train_df"], data_bundle["val_df"]], ignore_index=True)
        test_df: pd.DataFrame = data_bundle["test_df"]
        save_class_map(classes)

        print(
            f"\n=== Preparing Classical DIP Features ({img_size}×{img_size}, HOG={include_hog}) ===\n"
            f"Classes ({len(classes)}): {classes}\n"
            f"Train Pool: {len(train_pool_df)} | Unseen Test: {len(test_df)} "
            f"(exact MD5 overlap w/ train: {int(test_df['in_train_or_val_md5'].sum())})",
            flush=True,
        )

        def _tr_prog(i: int, tot: int, msg: str) -> None:
            if progress_callback:
                progress_callback(0.05 + 0.45 * (i / max(tot, 1)), msg)

        def _te_prog(i: int, tot: int, msg: str) -> None:
            if progress_callback:
                progress_callback(0.50 + 0.20 * (i / max(tot, 1)), msg)

        X_train, y_train, feat_names = extract_features_matrix(
            train_pool_df, img_size=img_size, include_hog=include_hog,
            progress_cb=_tr_prog, stage_label="Extracting train DIP features",
        )
        X_test, y_test, _ = extract_features_matrix(
            test_df, img_size=img_size, include_hog=include_hog,
            progress_cb=_te_prog, stage_label="Extracting test DIP features",
        )
        groups_train = train_pool_df["group_id"].astype(str).to_numpy()
        in_train_md5 = test_df["in_train_or_val_md5"].to_numpy()
    else:
        classes = cached_features["classes"]
        X_train = cached_features["X_train"]
        y_train = cached_features["y_train"]
        X_test = cached_features["X_test"]
        y_test = cached_features["y_test"]
        feat_names = cached_features["feat_names"]
        groups_train = cached_features["groups_train"]
        in_train_md5 = cached_features["in_train_md5"]

    print(f"Feature matrix ready -> Train: {X_train.shape} | Test: {X_test.shape}", flush=True)

    # Model-specific hyperparameters
    if model_key == "svm_rbf":
        hp = {"C": svm_c, "pca_components": pca_components, "use_pca": True}
    else:
        hp = {"n_estimators": rf_estimators, "max_depth": rf_max_depth, "min_samples_leaf": 2}

    # Grouped stratified cross-validation on training pool ONLY (no leakage across duplicates)
    if progress_callback:
        progress_callback(0.74, f"Running {cv_folds}-fold StratifiedGroupKFold CV for {display_name}...")
    n_splits = max(2, min(int(cv_folds), int(pd.Series(y_train).value_counts().min())))
    cv = StratifiedGroupKFold(n_splits=n_splits)

    pipe_cv = build_ml_pipeline(
        model_key=model_key,
        n_train_samples=int(len(X_train) * (n_splits - 1) / n_splits),
        n_features=X_train.shape[1],
        use_class_weights=use_class_weights,
        seed=seed,
        params=hp,
    )
    cv_acc = cross_val_score(pipe_cv, X_train, y_train, groups=groups_train, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_f1 = cross_val_score(pipe_cv, X_train, y_train, groups=groups_train, cv=cv, scoring="f1_weighted", n_jobs=-1)

    print(
        f"  {n_splits}-Fold CV ({display_name}) -> "
        f"Acc: {cv_acc.mean()*100:.2f}% ± {cv_acc.std()*100:.2f}% | "
        f"F1(W): {cv_f1.mean()*100:.2f}% ± {cv_f1.std()*100:.2f}%",
        flush=True,
    )

    # Compute grouped learning curve across 4 training fractions (for evaluation plots)
    if progress_callback:
        progress_callback(0.84, f"Fitting final {display_name} & evaluating on unseen test set...")
    frac_scores = []
    # Fit final pipeline on full training pool
    final_pipe = build_ml_pipeline(
        model_key=model_key,
        n_train_samples=len(X_train),
        n_features=X_train.shape[1],
        use_class_weights=use_class_weights,
        seed=seed,
        params=hp,
    )
    final_pipe.fit(X_train, y_train)

    # Evaluate on unseen test set
    y_probs = final_pipe.predict_proba(X_test)
    test_metrics = compute_classification_metrics(y_test, y_probs, class_names=classes, split_label="test")

    # Leakage-free deduplicated test subset
    clean_mask = ~in_train_md5
    dedup_metrics = None
    if 0 < int(clean_mask.sum()) < len(y_test):
        dedup_metrics = compute_classification_metrics(
            y_test[clean_mask], y_probs[clean_mask], class_names=classes, split_label="test_leakage_free"
        )

    # Extract top feature importances for Random Forest (great academic interpretability!)
    top_features: list[dict[str, Any]] = []
    clf_step = final_pipe.named_steps.get("clf")
    if hasattr(clf_step, "feature_importances_"):
        importances = clf_step.feature_importances_
        order = np.argsort(importances)[::-1][:20]
        top_features = [
            {"feature": feat_names[int(i)], "importance": round(float(importances[int(i)]), 5)}
            for i in order
        ]
    elif "pca" in final_pipe.named_steps:
        pca_step = final_pipe.named_steps["pca"]
        var_exp = float(np.sum(pca_step.explained_variance_ratio_))
        hp["pca_explained_variance"] = round(var_exp, 4)

    # Fold summary stored for plotting
    cv_curve = {
        "folds": [f"Fold {i+1}" for i in range(n_splits)],
        "fold_accuracy": [round(float(v), 4) for v in cv_acc],
        "fold_f1_weighted": [round(float(v), 4) for v in cv_f1],
        "mean_accuracy": round(float(cv_acc.mean()), 4),
        "std_accuracy": round(float(cv_acc.std()), 4),
        "mean_f1_weighted": round(float(cv_f1.mean()), 4),
        "std_f1_weighted": round(float(cv_f1.std()), 4),
    }

    total_time_sec = round(time.perf_counter() - t_start, 2)

    save_model_bundle(
        pipeline=final_pipe,
        model_key=model_key,
        classes=classes,
        img_size=img_size,
        include_hog=include_hog,
        feature_names=feat_names,
        save_path=spec["model_path"],
        extra={"hyperparameters": hp, "cv_summary": cv_curve},
    )

    payload = {
        "model_name": display_name,
        "model_key": model_key,
        "model_family": "Classical Machine Learning (No Deep Learning)",
        "img_size": img_size,
        "include_hog": include_hog,
        "n_features": int(X_train.shape[1]),
        "use_class_weights": use_class_weights,
        "clean_conflicting_train_dups": clean_conflicting_train_dups,
        "hyperparameters": hp,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "leaked_test_samples": int(in_train_md5.sum()),
        "cv_folds": n_splits,
        "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
        "cv_accuracy_std": round(float(cv_acc.std()), 4),
        "cv_f1_weighted_mean": round(float(cv_f1.mean()), 4),
        "cv_f1_weighted_std": round(float(cv_f1.std()), 4),
        "training_time_sec": total_time_sec,
        "classes": classes,
        "top_features": top_features,
        "test_metrics": test_metrics,
        "deduplicated_test_metrics": dedup_metrics,
    }

    spec["history_path"].write_text(json.dumps(cv_curve, indent=2), encoding="utf-8")
    spec["metrics_path"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _update_comparison_file()

    if progress_callback:
        progress_callback(1.0, f"{display_name} complete!")

    print(
        f"\n=== {display_name} Final Unseen Test Results ===\n"
        f"  Full Test (N={test_metrics['num_samples']}): "
        f"Acc={test_metrics['accuracy']*100:.2f}% | Prec(W)={test_metrics['precision_weighted']*100:.2f}% | "
        f"Rec(W)={test_metrics['recall_weighted']*100:.2f}% | F1(W)={test_metrics['f1_weighted']*100:.2f}% | "
        f"AUC={test_metrics['roc_auc_macro']}\n"
        + (
            f"  Leakage-Free Test (N={dedup_metrics['num_samples']}): "
            f"Acc={dedup_metrics['accuracy']*100:.2f}% | F1(W)={dedup_metrics['f1_weighted']*100:.2f}% | "
            f"AUC={dedup_metrics['roc_auc_macro']}\n"
            if dedup_metrics
            else ""
        )
        + f"  Saved model -> {spec['model_path']} ({spec['model_path'].stat().st_size / 1024:.1f} KB)\n"
        + f"  Total time -> {total_time_sec:.2f}s",
        flush=True,
    )
    return {"metrics": payload, "cv_summary": cv_curve}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Classical DIP + ML Bone Fracture Classifiers")
    parser.add_argument("--model", choices=["svm_rbf", "random_forest", "both"], default="both")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--svm-c", type=float, default=3.0)
    parser.add_argument("--pca-components", type=int, default=120)
    parser.add_argument("--rf-estimators", type=int, default=300)
    parser.add_argument("--no-hog", action="store_true")
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--dataset-dir", type=str, default=None)
    args = parser.parse_args()

    keys = ["svm_rbf", "random_forest"] if args.model == "both" else [args.model]
    include_hog = not args.no_hog

    # Extract features once and share across both models for speed
    cached = None
    if len(keys) > 1:
        data_bundle = prepare_splits(dataset_dir=args.dataset_dir, val_ratio=0.2, clean_conflicting_train_dups=True)
        classes = data_bundle["classes"]
        train_pool_df = pd.concat([data_bundle["train_df"], data_bundle["val_df"]], ignore_index=True)
        test_df = data_bundle["test_df"]
        save_class_map(classes)
        print(
            f"\n=== Extracting Shared DIP Feature Matrices ({FEATURE_IMAGE_SIZE}×{FEATURE_IMAGE_SIZE}, HOG={include_hog}) ===\n"
            f"Classes ({len(classes)}) | Train Pool: {len(train_pool_df)} | Unseen Test: {len(test_df)}",
            flush=True,
        )
        X_train, y_train, feat_names = extract_features_matrix(train_pool_df, FEATURE_IMAGE_SIZE, include_hog, stage_label="Train")
        X_test, y_test, _ = extract_features_matrix(test_df, FEATURE_IMAGE_SIZE, include_hog, stage_label="Test")
        cached = {
            "classes": classes,
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "feat_names": feat_names,
            "groups_train": train_pool_df["group_id"].astype(str).to_numpy(),
            "in_train_md5": test_df["in_train_or_val_md5"].to_numpy(),
        }

    for k in keys:
        train_and_evaluate(
            model_key=k,
            include_hog=include_hog,
            use_class_weights=not args.no_class_weights,
            cv_folds=args.cv_folds,
            svm_c=args.svm_c,
            pca_components=args.pca_components,
            rf_estimators=args.rf_estimators,
            dataset_dir=args.dataset_dir,
            cached_features=cached,
        )


if __name__ == "__main__":
    main()
