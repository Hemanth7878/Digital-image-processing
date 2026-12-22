"""2D Discrete Fourier Transform, frequency-domain filtering, and JPEG compression."""
from __future__ import annotations

import io
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image

from modules.preprocessing import compute_image_quality_metrics, to_grayscale


def compute_fft2(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute shifted 2D DFT and its log-magnitude spectrum (uint8 display)."""
    gray = to_grayscale(image).astype(np.float32)
    f = np.fft.fft2(gray)
    f_shift = np.fft.fftshift(f)
    magnitude = np.log1p(np.abs(f_shift))
    mx = float(magnitude.max())
    if mx > 1e-6:
        spec_u8 = np.clip((magnitude / mx) * 255.0, 0, 255).astype(np.uint8)
    else:
        spec_u8 = np.zeros_like(gray, dtype=np.uint8)
    return f_shift, spec_u8


def _create_frequency_mask(
    shape: tuple[int, int],
    cutoff: float,
    filter_type: str = "low_pass",
    mask_style: str = "gaussian",
    order: int = 2,
) -> np.ndarray:
    rows, cols = shape
    crow, ccol = rows // 2, cols // 2
    y = np.arange(rows) - crow
    x = np.arange(cols) - ccol
    yy, xx = np.meshgrid(y, x, indexing="ij")
    dist = np.sqrt(xx ** 2 + yy ** 2)
    d0 = max(float(cutoff), 1.0)

    if mask_style == "ideal":
        lp = (dist <= d0).astype(np.float32)
    elif mask_style == "butterworth":
        lp = 1.0 / (1.0 + (dist / d0) ** (2 * max(1, int(order))))
    else:  # gaussian
        lp = np.exp(-(dist ** 2) / (2.0 * (d0 ** 2)))

    if filter_type == "high_pass":
        return (1.0 - lp).astype(np.float32)
    return lp.astype(np.float32)


def apply_frequency_filter(
    image: np.ndarray,
    filter_type: str = "low_pass",
    cutoff: float = 40.0,
    mask_style: str = "gaussian",
    butterworth_order: int = 2,
) -> dict[str, Any]:
    """Apply frequency-domain low-pass or high-pass filter and reconstruct via inverse DFT."""
    t0 = time.perf_counter()
    gray = to_grayscale(image)
    f_shift, mag_spec = compute_fft2(gray)
    mask = _create_frequency_mask(
        gray.shape,
        cutoff=cutoff,
        filter_type=filter_type,
        mask_style=mask_style,
        order=butterworth_order,
    )
    filtered_shift = f_shift * mask
    filt_mag = np.log1p(np.abs(filtered_shift))
    mx = float(filt_mag.max())
    filt_spec_u8 = np.clip((filt_mag / max(mx, 1e-6)) * 255.0, 0, 255).astype(np.uint8)

    f_ishift = np.fft.ifftshift(filtered_shift)
    reconstructed = np.real(np.fft.ifft2(f_ishift))
    if filter_type == "high_pass":
        # Shift/scale for human visibility while retaining contrast
        r_min, r_max = float(reconstructed.min()), float(reconstructed.max())
        if r_max - r_min > 1e-6:
            recon_u8 = np.clip(((reconstructed - r_min) / (r_max - r_min)) * 255.0, 0, 255).astype(np.uint8)
        else:
            recon_u8 = np.zeros_like(gray, dtype=np.uint8)
    else:
        recon_u8 = np.clip(reconstructed, 0, 255).astype(np.uint8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = compute_image_quality_metrics(gray, recon_u8)

    return {
        "original": gray,
        "magnitude_spectrum": mag_spec,
        "mask_display": np.clip(mask * 255.0, 0, 255).astype(np.uint8),
        "filtered_spectrum": filt_spec_u8,
        "reconstructed": recon_u8,
        "filter_type": filter_type,
        "mask_style": mask_style,
        "cutoff": cutoff,
        "processing_time_ms": round(elapsed_ms, 2),
        "metrics": metrics,
    }


def demonstrate_jpeg_compression(
    image: np.ndarray,
    quality_levels: list[int] | None = None,
) -> dict[str, Any]:
    """Compress image across JPEG quality levels and measure file size & quality metrics."""
    if quality_levels is None:
        quality_levels = [95, 75, 50, 25, 10]
    gray = to_grayscale(image)
    pil_orig = Image.fromarray(gray, mode="L")

    # Baseline uncompressed raw PNG size for fair comparison
    png_buf = io.BytesIO()
    pil_orig.save(png_buf, format="PNG")
    raw_png_bytes = len(png_buf.getvalue())
    raw_pixel_bytes = gray.size

    results = []
    reconstructed_images = {}
    for q in quality_levels:
        q_int = int(np.clip(q, 1, 100))
        buf = io.BytesIO()
        pil_orig.save(buf, format="JPEG", quality=q_int, optimize=True)
        jpeg_bytes = buf.getvalue()
        size_kb = len(jpeg_bytes) / 1024.0
        comp_ratio = raw_pixel_bytes / max(len(jpeg_bytes), 1)
        png_savings_pct = (1.0 - len(jpeg_bytes) / max(raw_png_bytes, 1)) * 100.0

        decoded = np.array(Image.open(io.BytesIO(jpeg_bytes)).convert("L"), dtype=np.uint8)
        m = compute_image_quality_metrics(gray, decoded)
        reconstructed_images[q_int] = decoded
        results.append({
            "JPEG Quality": q_int,
            "File Size (KB)": round(size_kb, 2),
            "Compression Ratio (vs Raw)": round(comp_ratio, 2),
            "Size vs PNG (%)": round(100.0 - png_savings_pct, 1),
            "MSE": m["mse"],
            "PSNR (dB)": m["psnr"],
            "SSIM": m["ssim"],
        })

    return {
        "raw_pixel_kb": round(raw_pixel_bytes / 1024.0, 2),
        "png_baseline_kb": round(raw_png_bytes / 1024.0, 2),
        "table": results,
        "images": reconstructed_images,
    }
