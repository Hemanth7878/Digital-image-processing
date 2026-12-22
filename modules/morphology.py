"""Morphological image processing operations using OpenCV."""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from modules.preprocessing import to_grayscale


def _get_kernel(kernel_size: int = 5, shape: str = "ellipse") -> np.ndarray:
    k = max(1, int(kernel_size) | 1)
    shape_l = shape.lower()
    if shape_l == "rect" or shape_l == "rectangular":
        stype = cv2.MORPH_RECT
    elif shape_l == "cross":
        stype = cv2.MORPH_CROSS
    else:
        stype = cv2.MORPH_ELLIPSE
    return cv2.getStructuringElement(stype, (k, k))


def apply_morphology(
    image: np.ndarray,
    kernel_size: int = 5,
    shape: str = "ellipse",
    iterations: int = 1,
    apply_on_binary: bool = False,
) -> dict[str, Any]:
    """Run Erosion, Dilation, Opening, and Closing with configurable structuring element."""
    base = to_grayscale(image)
    if apply_on_binary:
        _, target = cv2.threshold(base, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        target = base

    kernel = _get_kernel(kernel_size=kernel_size, shape=shape)
    iters = max(1, int(iterations))

    t0 = time.perf_counter()
    erosion = cv2.erode(target, kernel, iterations=iters)
    t_erode = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    dilation = cv2.dilate(target, kernel, iterations=iters)
    t_dilate = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    opening = cv2.morphologyEx(target, cv2.MORPH_OPEN, kernel, iterations=iters)
    t_open = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    closing = cv2.morphologyEx(target, cv2.MORPH_CLOSE, kernel, iterations=iters)
    t_close = (time.perf_counter() - t0) * 1000.0

    k_odd = max(1, int(kernel_size) | 1)
    return {
        "input": target,
        "kernel_size": k_odd,
        "kernel_shape": shape,
        "iterations": iters,
        "binary_mode": apply_on_binary,
        "erosion": erosion,
        "dilation": dilation,
        "opening": opening,
        "closing": closing,
        "timings_ms": {
            "Erosion": round(t_erode, 2),
            "Dilation": round(t_dilate, 2),
            "Opening": round(t_open, 2),
            "Closing": round(t_close, 2),
        },
    }
