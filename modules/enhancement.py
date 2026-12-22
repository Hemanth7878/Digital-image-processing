"""Digital image enhancement techniques using OpenCV with timing & metrics."""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from modules.preprocessing import compute_image_quality_metrics, to_grayscale


def adjust_brightness_contrast(
    image: np.ndarray,
    brightness: int = 0,
    contrast: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Linear intensity transform: out = clip(contrast * img + brightness, 0, 255)."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    out = cv2.convertScaleAbs(gray, alpha=float(contrast), beta=float(brightness))
    return out, (time.perf_counter() - t0) * 1000.0


def apply_histogram_equalization(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Global histogram equalization on grayscale image."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    out = cv2.equalizeHist(gray)
    return out, (time.perf_counter() - t0) * 1000.0


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid_size: int = 8,
) -> tuple[np.ndarray, float]:
    """Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    grid = max(2, int(tile_grid_size))
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
    out = clahe.apply(gray)
    return out, (time.perf_counter() - t0) * 1000.0


def apply_gaussian_filter(
    image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Gaussian smoothing filter."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    k = max(3, int(kernel_size) | 1)
    out = cv2.GaussianBlur(gray, (k, k), sigmaX=float(sigma))
    return out, (time.perf_counter() - t0) * 1000.0


def apply_median_filter(image: np.ndarray, kernel_size: int = 5) -> tuple[np.ndarray, float]:
    """Non-linear median filter effective against salt-and-pepper noise."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    k = max(3, int(kernel_size) | 1)
    out = cv2.medianBlur(gray, k)
    return out, (time.perf_counter() - t0) * 1000.0


def apply_bilateral_filter(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> tuple[np.ndarray, float]:
    """Edge-preserving bilateral filter."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    d = max(3, int(diameter))
    out = cv2.bilateralFilter(gray, d=d, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))
    return out, (time.perf_counter() - t0) * 1000.0


def apply_sharpening(
    image: np.ndarray,
    strength: float = 1.5,
    method: str = "unsharp_mask",
) -> tuple[np.ndarray, float]:
    """Sharpen bone cortical boundaries using unsharp masking or Laplacian kernel."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    if method == "kernel":
        s = float(strength)
        kernel = np.array(
            [
                [0, -s, 0],
                [-s, 1 + 4 * s, -s],
                [0, -s, 0],
            ],
            dtype=np.float32,
        )
        out = np.clip(cv2.filter2D(gray.astype(np.float32), -1, kernel), 0, 255).astype(np.uint8)
    else:
        blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
        out = cv2.addWeighted(gray, 1.0 + float(strength), blur, -float(strength), 0)
    return out, (time.perf_counter() - t0) * 1000.0


def apply_noise_reduction(
    image: np.ndarray,
    h: float = 10.0,
    template_window: int = 7,
    search_window: int = 21,
) -> tuple[np.ndarray, float]:
    """Fast Non-Local Means denoising tailored for medical X-ray grain."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    tw = max(3, int(template_window) | 1)
    sw = max(tw + 2, int(search_window) | 1)
    out = cv2.fastNlMeansDenoising(gray, None, h=float(h), templateWindowSize=tw, searchWindowSize=sw)
    return out, (time.perf_counter() - t0) * 1000.0


ENHANCEMENT_METHODS = [
    "Brightness & Contrast Adjustment",
    "Histogram Equalization",
    "CLAHE (Adaptive Equalization)",
    "Gaussian Filtering",
    "Median Filtering",
    "Bilateral Filtering",
    "Image Sharpening",
    "Noise Reduction (Non-Local Means)",
]


def run_enhancement(
    image: np.ndarray,
    method: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified dispatcher returning enhanced image, timing, parameters, and quality metrics."""
    p = params or {}
    ref_gray = to_grayscale(image)

    if method == "Brightness & Contrast Adjustment":
        out, ms = adjust_brightness_contrast(
            ref_gray, brightness=p.get("brightness", 0), contrast=p.get("contrast", 1.2)
        )
    elif method == "Histogram Equalization":
        out, ms = apply_histogram_equalization(ref_gray)
    elif method == "CLAHE (Adaptive Equalization)":
        out, ms = apply_clahe(
            ref_gray, clip_limit=p.get("clip_limit", 2.5), tile_grid_size=p.get("tile_grid_size", 8)
        )
    elif method == "Gaussian Filtering":
        out, ms = apply_gaussian_filter(
            ref_gray, kernel_size=p.get("kernel_size", 5), sigma=p.get("sigma", 0.0)
        )
    elif method == "Median Filtering":
        out, ms = apply_median_filter(ref_gray, kernel_size=p.get("kernel_size", 5))
    elif method == "Bilateral Filtering":
        out, ms = apply_bilateral_filter(
            ref_gray,
            diameter=p.get("diameter", 9),
            sigma_color=p.get("sigma_color", 75.0),
            sigma_space=p.get("sigma_space", 75.0),
        )
    elif method == "Image Sharpening":
        out, ms = apply_sharpening(
            ref_gray, strength=p.get("strength", 1.2), method=p.get("sharp_method", "unsharp_mask")
        )
    elif method == "Noise Reduction (Non-Local Means)":
        out, ms = apply_noise_reduction(
            ref_gray,
            h=p.get("h", 10.0),
            template_window=p.get("template_window", 7),
            search_window=p.get("search_window", 21),
        )
    else:
        raise ValueError(f"Unknown enhancement method: {method}")

    metrics = compute_image_quality_metrics(ref_gray, out)
    return {
        "method": method,
        "original": ref_gray,
        "processed": out,
        "processing_time_ms": round(ms, 2),
        "metrics": metrics,
        "params": p,
    }


def apply_all_enhancements_summary(image: np.ndarray) -> list[dict[str, Any]]:
    """Run all default enhancement methods for benchmarking/comparison table."""
    results = []
    for m in ENHANCEMENT_METHODS:
        res = run_enhancement(image, m, {})
        results.append({
            "Method": m,
            "Time (ms)": res["processing_time_ms"],
            "MSE": res["metrics"]["mse"],
            "PSNR (dB)": res["metrics"]["psnr"],
            "SSIM": res["metrics"]["ssim"],
        })
    return results
