"""Image segmentation and edge detection methods for bone X-ray analysis."""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from modules.preprocessing import to_grayscale


def apply_binary_threshold(image: np.ndarray, threshold: int = 127) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    _, mask = cv2.threshold(gray, int(threshold), 255, cv2.THRESH_BINARY)
    return mask, (time.perf_counter() - t0) * 1000.0


def apply_adaptive_threshold(
    image: np.ndarray,
    block_size: int = 15,
    c: int = 4,
    method: str = "gaussian",
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    bs = max(3, int(block_size) | 1)
    adapt = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    mask = cv2.adaptiveThreshold(gray, 255, adapt, cv2.THRESH_BINARY, bs, int(c))
    return mask, (time.perf_counter() - t0) * 1000.0


def apply_otsu_threshold(image: np.ndarray, blur_k: int = 5) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    k = max(3, int(blur_k) | 1)
    blurred = cv2.GaussianBlur(gray, (k, k), 0)
    thresh_val, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, float(thresh_val), (time.perf_counter() - t0) * 1000.0


def apply_canny_edges(
    image: np.ndarray,
    low_thresh: int = 50,
    high_thresh: int = 150,
    aperture: int = 3,
) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, int(low_thresh), int(high_thresh), apertureSize=int(aperture))
    return edges, (time.perf_counter() - t0) * 1000.0


def apply_sobel_edges(image: np.ndarray, ksize: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    k = ksize if ksize in (1, 3, 5, 7) else 3
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    mx = float(mag.max())
    mag_u8 = np.clip((mag / max(mx, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    sx_u8 = cv2.convertScaleAbs(sx)
    sy_u8 = cv2.convertScaleAbs(sy)
    return mag_u8, sx_u8, sy_u8, (time.perf_counter() - t0) * 1000.0


def detect_contours_overlay(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    min_area_px: int = 150,
) -> tuple[np.ndarray, int, float, float]:
    """Detect contours on a binary mask and draw cyan overlays on the X-ray."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    if mask is None:
        _, mask, _ = apply_otsu_threshold(gray)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= float(min_area_px)]
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.drawContours(overlay, valid, -1, (0, 212, 255), 2)
    largest_area = max((cv2.contourArea(c) for c in valid), default=0.0)
    return overlay, len(valid), round(float(largest_area), 1), (time.perf_counter() - t0) * 1000.0


def apply_threshold_segmentation(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Segment brighter bone-like regions using Otsu mask + mild morphological cleanup."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    otsu_mask, thresh_val, _ = apply_otsu_threshold(gray)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    segmented = cv2.bitwise_and(gray, gray, mask=cleaned)
    return cleaned, segmented, thresh_val, (time.perf_counter() - t0) * 1000.0


def run_all_segmentation(
    image: np.ndarray,
    binary_thresh: int = 127,
    adaptive_block: int = 15,
    adaptive_c: int = 4,
    canny_low: int = 50,
    canny_high: int = 150,
    sobel_ksize: int = 3,
    min_contour_area: int = 150,
) -> dict[str, Any]:
    """Execute all required segmentation and edge detection methods."""
    gray = to_grayscale(image)
    binary, t_bin = apply_binary_threshold(gray, threshold=binary_thresh)
    adaptive, t_ada = apply_adaptive_threshold(gray, block_size=adaptive_block, c=adaptive_c)
    otsu, otsu_val, t_otsu = apply_otsu_threshold(gray)
    canny, t_can = apply_canny_edges(gray, low_thresh=canny_low, high_thresh=canny_high)
    sobel_mag, sobel_x, sobel_y, t_sob = apply_sobel_edges(gray, ksize=sobel_ksize)
    seg_mask, seg_region, _, t_seg = apply_threshold_segmentation(gray)
    contour_overlay, n_contours, largest_area, t_con = detect_contours_overlay(
        gray, mask=seg_mask, min_area_px=min_contour_area
    )

    foreground_pct = round(float(np.mean(seg_mask > 0) * 100.0), 2)
    edge_density_pct = round(float(np.mean(canny > 0) * 100.0), 2)

    return {
        "original": gray,
        "binary": binary,
        "adaptive": adaptive,
        "otsu": otsu,
        "otsu_threshold": round(otsu_val, 1),
        "canny": canny,
        "sobel_mag": sobel_mag,
        "sobel_x": sobel_x,
        "sobel_y": sobel_y,
        "contour_overlay": contour_overlay,
        "contour_count": n_contours,
        "largest_contour_area": largest_area,
        "seg_mask": seg_mask,
        "segmented_region": seg_region,
        "foreground_pct": foreground_pct,
        "edge_density_pct": edge_density_pct,
        "timings_ms": {
            "Binary Threshold": round(t_bin, 2),
            "Adaptive Threshold": round(t_ada, 2),
            "Otsu Threshold": round(t_otsu, 2),
            "Canny Edge": round(t_can, 2),
            "Sobel Edge": round(t_sob, 2),
            "Contours": round(t_con, 2),
            "Threshold Segmentation": round(t_seg, 2),
        },
    }
