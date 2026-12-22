"""Classification evaluation metrics and dark-theme visualization utilities."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

BG_DARK = "#060D1F"
PANEL_BG = "#0B1630"
GRID_COLOR = "#1E3A6E"
TEXT_COLOR = "#E2E8F0"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    split_label: str = "test",
) -> dict[str, Any]:
    """Compute complete classification metrics from true labels and predicted probabilities."""
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    y_pred = np.argmax(y_probs, axis=1)
    n_classes = len(class_names)
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    report_dict = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
    )

    # ROC-AUC and curve points (binary or multiclass One-vs-Rest)
    roc_data: dict[str, Any] = {"available": False, "macro_auc": None, "curves": {}}
    try:
        present = np.unique(y_true)
        if n_classes == 2 and len(present) == 2:
            fpr, tpr, _ = roc_curve(y_true, y_probs[:, 1])
            roc_auc = float(auc(fpr, tpr))
            roc_data = {
                "available": True,
                "mode": "binary",
                "macro_auc": round(roc_auc, 4),
                "curves": {
                    class_names[1]: {
                        "fpr": [round(float(v), 4) for v in fpr],
                        "tpr": [round(float(v), 4) for v in tpr],
                        "auc": round(roc_auc, 4),
                    }
                },
            }
        elif n_classes > 2 and len(present) >= 2:
            y_bin = label_binarize(y_true, classes=labels)
            valid_aucs = []
            curves = {}
            for i, cname in enumerate(class_names):
                if y_bin[:, i].sum() > 0 and y_bin[:, i].sum() < len(y_true):
                    fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
                    c_auc = float(auc(fpr, tpr))
                    valid_aucs.append(c_auc)
                    # Subsample to keep JSON compact
                    if len(fpr) > 120:
                        idx = np.linspace(0, len(fpr) - 1, 120, dtype=int)
                        fpr, tpr = fpr[idx], tpr[idx]
                    curves[cname] = {
                        "fpr": [round(float(v), 4) for v in fpr],
                        "tpr": [round(float(v), 4) for v in tpr],
                        "auc": round(c_auc, 4),
                    }
            if valid_aucs:
                try:
                    macro_auc = float(roc_auc_score(y_bin, y_probs, average="macro", multi_class="ovr"))
                except ValueError:
                    macro_auc = float(np.mean(valid_aucs))
                roc_data = {
                    "available": True,
                    "mode": "ovr_multiclass",
                    "macro_auc": round(macro_auc, 4),
                    "curves": curves,
                }
    except Exception:
        pass

    return {
        "split": split_label,
        "num_samples": int(len(y_true)),
        "num_classes": int(n_classes),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_macro": round(rec_macro, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_macro": round(f1_macro, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc_macro": roc_data.get("macro_auc"),
        "confusion_matrix": cm,
        "class_names": class_names,
        "classification_report": report_dict,
        "roc": roc_data,
    }


def load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def report_dict_to_dataframe(report_dict: dict[str, Any]) -> pd.DataFrame:
    """Convert sklearn classification_report dict into a clean Pandas DataFrame."""
    rows = []
    for k, v in report_dict.items():
        if isinstance(v, dict):
            rows.append({
                "Class / Summary": k,
                "Precision": round(float(v.get("precision", 0.0)), 4),
                "Recall": round(float(v.get("recall", 0.0)), 4),
                "F1-Score": round(float(v.get("f1-score", 0.0)), 4),
                "Support": int(v.get("support", 0)),
            })
        elif k == "accuracy":
            rows.append({
                "Class / Summary": "overall accuracy",
                "Precision": round(float(v), 4),
                "Recall": round(float(v), 4),
                "F1-Score": round(float(v), 4),
                "Support": int(report_dict.get("macro avg", {}).get("support", 0)),
            })
    return pd.DataFrame(rows)


def plot_training_curves(history: dict[str, Any], model_name: str = "Model") -> plt.Figure:
    """Plot training vs validation accuracy and loss curves."""
    epochs = list(range(1, len(history.get("train_loss", [])) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor=BG_DARK)

    # Accuracy
    ax1 = axes[0]
    ax1.set_facecolor(PANEL_BG)
    ax1.plot(epochs, [v * 100 for v in history.get("train_acc", [])], color="#00D4FF", marker="o", markersize=4, linewidth=2, label="Train Accuracy")
    ax1.plot(epochs, [v * 100 for v in history.get("val_acc", [])], color="#10B981", marker="s", markersize=4, linewidth=2, label="Val Accuracy")
    ax1.set_title(f"{model_name} — Accuracy (%)", color=TEXT_COLOR, fontsize=11, fontweight="bold")
    ax1.set_xlabel("Epoch", color="#94A3B8", fontsize=9)
    ax1.set_ylabel("Accuracy (%)", color="#94A3B8", fontsize=9)
    ax1.tick_params(colors="#94A3B8", labelsize=8)
    ax1.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.55)
    ax1.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)
    for sp in ax1.spines.values():
        sp.set_color(GRID_COLOR)

    # Loss
    ax2 = axes[1]
    ax2.set_facecolor(PANEL_BG)
    ax2.plot(epochs, history.get("train_loss", []), color="#2E8BFF", marker="o", markersize=4, linewidth=2, label="Train Loss")
    ax2.plot(epochs, history.get("val_loss", []), color="#F59E0B", marker="s", markersize=4, linewidth=2, label="Val Loss")
    ax2.set_title(f"{model_name} — Cross-Entropy Loss", color=TEXT_COLOR, fontsize=11, fontweight="bold")
    ax2.set_xlabel("Epoch", color="#94A3B8", fontsize=9)
    ax2.set_ylabel("Loss", color="#94A3B8", fontsize=9)
    ax2.tick_params(colors="#94A3B8", labelsize=8)
    ax2.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.55)
    ax2.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)
    for sp in ax2.spines.values():
        sp.set_color(GRID_COLOR)

    fig.tight_layout(pad=1.6)
    return fig


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    class_names: list[str],
    title: str = "Confusion Matrix",
    normalize: bool = False,
) -> plt.Figure:
    """Render a clean dark-navy confusion matrix heatmap."""
    mat = np.asarray(cm, dtype=np.float64)
    if normalize:
        row_sums = mat.sum(axis=1, keepdims=True)
        disp = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0)
        fmt = ".2f"
    else:
        disp = mat
        fmt = ".0f"

    short_names = [c.replace(" fracture", "").replace(" Fracture", "") for c in class_names]
    fig_size = max(6.5, len(class_names) * 0.68)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85), facecolor=BG_DARK)
    ax.set_facecolor(PANEL_BG)
    im = ax.imshow(disp, cmap="Blues", aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#94A3B8", labelsize=8)

    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(short_names, rotation=40, ha="right", color=TEXT_COLOR, fontsize=8)
    ax.set_yticklabels(short_names, color=TEXT_COLOR, fontsize=8)
    ax.set_xlabel("Predicted Class", color="#94A3B8", fontsize=10, labelpad=8)
    ax.set_ylabel("True Class", color="#94A3B8", fontsize=10, labelpad=8)
    ax.set_title(title, color=TEXT_COLOR, fontsize=12, fontweight="bold", pad=12)

    thresh = disp.max() * 0.55 if disp.max() > 0 else 0.5
    for i in range(disp.shape[0]):
        for j in range(disp.shape[1]):
            val = disp[i, j]
            ax.text(
                j, i, format(val, fmt),
                ha="center", va="center",
                color="#FFFFFF" if val > thresh else "#0F172A" if disp.max() > 0 and val > thresh * 0.5 else "#94A3B8",
                fontsize=7.5 if len(class_names) > 8 else 9,
                fontweight="bold" if i == j else "normal",
            )

    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    fig.tight_layout()
    return fig



def plot_roc_curves(roc_data: dict[str, Any], model_name: str = "Model") -> plt.Figure:
    """Plot binary or One-vs-Rest multiclass ROC curves."""
    fig, ax = plt.subplots(figsize=(8.0, 5.5), facecolor=BG_DARK)
    ax.set_facecolor(PANEL_BG)

    curves = roc_data.get("curves", {})
    cmap = matplotlib.colormaps["tab20"].resampled(max(len(curves), 1))
    for idx, (cname, cdata) in enumerate(curves.items()):
        short = cname.replace(" fracture", "").replace(" Fracture", "")
        ax.plot(
            cdata["fpr"], cdata["tpr"],
            color=cmap(idx), linewidth=1.6,
            label=f"{short} (AUC={cdata['auc']:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.2, label="Random Chance (0.500)")
    macro_auc = roc_data.get("macro_auc")
    title = f"{model_name} — ROC Curves"
    if macro_auc is not None:
        title += f" (Macro AUC = {macro_auc:.3f})"
    ax.set_title(title, color=TEXT_COLOR, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate", color="#94A3B8", fontsize=9)
    ax.set_ylabel("True Positive Rate", color="#94A3B8", fontsize=9)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.02)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, color=GRID_COLOR, linestyle="--", alpha=0.55)
    ax.legend(
        loc="lower right",
        facecolor=PANEL_BG,
        edgecolor=GRID_COLOR,
        labelcolor=TEXT_COLOR,
        fontsize=7.2 if len(curves) > 6 else 8.5,
        ncol=2 if len(curves) > 6 else 1,
    )
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    fig.tight_layout()
    return fig



def plot_cv_scores(cv_summary: dict[str, Any], model_name: str = "Model") -> plt.Figure:
    """Plot StratifiedGroupKFold cross-validation Accuracy and Weighted F1 per fold."""
    folds = cv_summary.get("folds", [])
    accs = [v * 100 for v in cv_summary.get("fold_accuracy", [])]
    f1s = [v * 100 for v in cv_summary.get("fold_f1_weighted", [])]
    x = np.arange(len(folds))
    w = 0.36

    fig, ax = plt.subplots(figsize=(9.0, 4.0), facecolor=BG_DARK)
    ax.set_facecolor(PANEL_BG)
    b1 = ax.bar(x - w / 2, accs, w, color="#2E8BFF", label="Fold Accuracy (%)")
    b2 = ax.bar(x + w / 2, f1s, w, color="#00D4FF", label="Fold Weighted F1 (%)")
    ax.axhline(
        cv_summary.get("mean_accuracy", 0) * 100,
        color="#10B981", linestyle="--", linewidth=1.4,
        label=f"Mean Acc ({cv_summary.get('mean_accuracy', 0)*100:.1f}%)",
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", color=TEXT_COLOR, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(folds, color=TEXT_COLOR, fontsize=9)
    ax.set_ylim(0, min(105, max(accs + f1s + [20]) + 15))
    ax.set_ylabel("Score (%)", color="#94A3B8", fontsize=9)
    ax.set_title(f"{model_name} — Grouped Cross-Validation Scores", color=TEXT_COLOR, fontsize=11.5, fontweight="bold")
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, axis="y", color=GRID_COLOR, linestyle="--", alpha=0.55)
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    fig.tight_layout()
    return fig


def plot_feature_importance(top_features: list[dict[str, Any]], model_name: str = "Random Forest") -> plt.Figure:
    """Plot top-20 DIP feature importances for tree-based classifiers."""
    items = list(reversed(top_features[:20]))
    names = [d["feature"] for d in items]
    vals = [d["importance"] for d in items]

    fig, ax = plt.subplots(figsize=(9.0, 5.2), facecolor=BG_DARK)
    ax.set_facecolor(PANEL_BG)
    ax.barh(names, vals, color="#00D4FF", alpha=0.88)
    ax.set_title(f"{model_name} — Top {len(items)} Most Important DIP Features", color=TEXT_COLOR, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Gini Importance", color="#94A3B8", fontsize=9)
    ax.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax.grid(True, axis="x", color=GRID_COLOR, linestyle="--", alpha=0.55)
    for sp in ax.spines.values():
        sp.set_color(GRID_COLOR)
    fig.tight_layout()
    return fig
