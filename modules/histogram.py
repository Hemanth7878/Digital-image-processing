"""Histogram processing and Matplotlib visualizations for bone X-ray images."""
from __future__ import annotations

from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from modules.enhancement import apply_clahe, apply_histogram_equalization
from modules.preprocessing import to_grayscale

BG_DARK = "#060D1F"
PANEL_BG = "#0B1630"
GRID_COLOR = "#1E3A6E"
TEXT_COLOR = "#E2E8F0"
ACCENT_BLUE = "#2E8BFF"
ACCENT_CYAN = "#00D4FF"
ACCENT_GREEN = "#10B981"


def _style_ax(ax: plt.Axes, title: str, xlabel: str = "Pixel Intensity (0–255)", ylabel: str = "Pixel Count") -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color="#94A3B8", fontsize=9)
    ax.set_ylabel(ylabel, color="#94A3B8", fontsize=9)
    ax.tick_params(colors="#94A3B8", labelsize=8)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)


def compute_intensity_stats(image: np.ndarray) -> dict[str, Any]:
    """Compute pixel intensity distribution metrics."""
    gray = to_grayscale(image).astype(np.float64)
    flat = gray.ravel()
    mean = float(flat.mean())
    std = float(flat.std())
    skew = float(np.mean(((flat - mean) / std) ** 3)) if std > 1e-6 else 0.0
    hist, _ = np.histogram(flat, bins=256, range=(0, 256))
    prob = hist / max(hist.sum(), 1)
    entropy = float(-np.sum(prob[prob > 0] * np.log2(prob[prob > 0])))
    p5, p25, p50, p75, p95 = np.percentile(flat, [5, 25, 50, 75, 95])
    return {
        "mean": round(mean, 2),
        "std": round(std, 2),
        "median": round(float(p50), 2),
        "min": int(flat.min()),
        "max": int(flat.max()),
        "p5": round(float(p5), 1),
        "p25": round(float(p25), 1),
        "p75": round(float(p75), 1),
        "p95": round(float(p95), 1),
        "dynamic_range": int(flat.max() - flat.min()),
        "skewness": round(skew, 3),
        "entropy": round(entropy, 3),
    }


def plot_grayscale_histogram(image: np.ndarray, title: str = "Grayscale Intensity Histogram & CDF") -> plt.Figure:
    """Plot grayscale histogram with overlaid Cumulative Distribution Function (CDF)."""
    gray = to_grayscale(image)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    cdf = hist.cumsum()
    cdf_norm = cdf / max(cdf.max(), 1)

    fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor=BG_DARK)
    x = np.arange(256)
    ax.fill_between(x, hist, color=ACCENT_BLUE, alpha=0.45, label="Pixel Count")
    ax.plot(x, hist, color=ACCENT_CYAN, linewidth=1.2)
    _style_ax(ax, title)
    ax.set_xlim(0, 255)

    ax2 = ax.twinx()
    ax2.plot(x, cdf_norm * 100, color="#F59E0B", linewidth=1.5, linestyle="-", label="CDF (%)")
    ax2.set_ylabel("Cumulative %", color="#F59E0B", fontsize=9)
    ax2.tick_params(colors="#F59E0B", labelsize=8)
    ax2.set_ylim(0, 105)
    for spine in ax2.spines.values():
        spine.set_color(GRID_COLOR)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)
    fig.tight_layout()
    return fig


def plot_rgb_histogram(rgb_image: np.ndarray, title: str = "RGB Channel Intensity Histogram") -> plt.Figure:
    """Plot Red, Green, and Blue channel histograms."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8), facecolor=BG_DARK)
    colors = [("Red", "#EF4444"), ("Green", "#10B981"), ("Blue", "#3B82F6")]
    x = np.arange(256)
    for idx, (label, color) in enumerate(colors):
        hist = cv2.calcHist([rgb_image], [idx], None, [256], [0, 256]).ravel()
        ax.plot(x, hist, color=color, linewidth=1.4, label=f"{label} Channel")
        ax.fill_between(x, hist, color=color, alpha=0.12)
    _style_ax(ax, title)
    ax.set_xlim(0, 255)
    ax.legend(loc="upper right", facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, fontsize=8)
    fig.tight_layout()
    return fig


def plot_histogram_comparison(
    original: np.ndarray,
    equalized: np.ndarray,
    clahe_img: np.ndarray,
) -> plt.Figure:
    """Generate a 2×3 visual comparison: images (top) and histograms (bottom)."""
    orig_g = to_grayscale(original)
    eq_g = to_grayscale(equalized)
    cl_g = to_grayscale(clahe_img)

    items = [
        ("Original X-ray", orig_g, ACCENT_BLUE),
        ("Histogram Equalized", eq_g, "#F59E0B"),
        ("CLAHE Enhanced", cl_g, ACCENT_GREEN),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8), facecolor=BG_DARK)
    x = np.arange(256)
    for col, (label, img, color) in enumerate(items):
        ax_img = axes[0, col]
        ax_img.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(label, color=TEXT_COLOR, fontsize=11, fontweight="bold", pad=8)
        ax_img.axis("off")

        ax_h = axes[1, col]
        hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
        ax_h.fill_between(x, hist, color=color, alpha=0.45)
        ax_h.plot(x, hist, color=color, linewidth=1.1)
        _style_ax(ax_h, f"{label} Histogram", xlabel="Intensity", ylabel="Pixels")
        ax_h.set_xlim(0, 255)

    fig.tight_layout(pad=1.6)
    return fig


def run_full_histogram_analysis(
    rgb_image: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: int = 8,
) -> dict[str, Any]:
    """Compute grayscale, equalized, and CLAHE images plus intensity distributions."""
    gray = to_grayscale(rgb_image)
    eq_img, eq_ms = apply_histogram_equalization(gray)
    clahe_img, cl_ms = apply_clahe(gray, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return {
        "gray": gray,
        "equalized": eq_img,
        "clahe": clahe_img,
        "eq_time_ms": round(eq_ms, 2),
        "clahe_time_ms": round(cl_ms, 2),
        "stats_original": compute_intensity_stats(gray),
        "stats_equalized": compute_intensity_stats(eq_img),
        "stats_clahe": compute_intensity_stats(clahe_img),
    }
