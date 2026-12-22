"""Intensity, GLCM texture, LBP, FFT energy, HOG, entropy, and shape feature extraction."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import shannon_entropy

from config import FEATURE_IMAGE_SIZE
from modules.preprocessing import to_grayscale


def extract_features(
    image: np.ndarray,
    image_name: str = "uploaded_xray",
    glcm_distance: int = 1,
    min_shape_area_ratio: float = 0.005,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Extract intensity, texture (GLCM + entropy), and shape features for UI/CSV display.

    Safely handles X-rays where a meaningful dominant contour cannot be extracted.
    Returns (feature_dict, dataframe, diagnostics).
    """
    gray = to_grayscale(image)
    gray_f = gray.astype(np.float64)

    # 1. Colour / Intensity features
    mean_val = float(gray_f.mean())
    std_val = float(gray_f.std())
    var_val = float(gray_f.var())
    min_val = float(gray_f.min())
    max_val = float(gray_f.max())

    # 2. Texture features (quantize to 64 levels for stable & fast GLCM)
    quantized = (gray // 4).astype(np.uint8)
    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    glcm = graycomatrix(
        quantized,
        distances=[max(1, int(glcm_distance))],
        angles=angles,
        levels=64,
        symmetric=True,
        normed=True,
    )
    contrast = float(np.mean(graycoprops(glcm, "contrast")))
    correlation = float(np.mean(graycoprops(glcm, "correlation")))
    energy = float(np.mean(graycoprops(glcm, "energy")))
    homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    entropy = float(shannon_entropy(gray))

    # 3. Shape features via Otsu foreground contour (guarded against degenerate masks)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    total_pixels = float(gray.shape[0] * gray.shape[1])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shape_valid = False
    shape_note = "Extracted from largest Otsu foreground contour."
    area = perimeter = aspect_ratio = circularity = None
    bbox_str = "N/A"
    bbox_tuple = None
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    if contours:
        largest = max(contours, key=cv2.contourArea)
        c_area = float(cv2.contourArea(largest))
        c_perim = float(cv2.arcLength(largest, True))
        if c_area >= total_pixels * min_shape_area_ratio and c_area <= total_pixels * 0.98 and c_perim > 0:
            x, y, w, h = cv2.boundingRect(largest)
            shape_valid = True
            area = round(c_area, 2)
            perimeter = round(c_perim, 2)
            aspect_ratio = round(w / max(h, 1), 4)
            circularity = round((4.0 * math.pi * c_area) / (c_perim ** 2), 4)
            bbox_str = f"(x={x}, y={y}, w={w}, h={h})"
            bbox_tuple = (x, y, w, h)
            cv2.drawContours(overlay, [largest], -1, (0, 212, 255), 2)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (16, 185, 129), 2)
        elif c_area > total_pixels * 0.98:
            shape_note = (
                "No isolated bone shape extracted: Otsu foreground covered >98% of the frame "
                "(common in tightly cropped or uniformly bright X-rays)."
            )
        else:
            shape_note = (
                "No meaningful bone shape extracted: detected contours were too small "
                "(<0.5% of image area)."
            )
    else:
        shape_note = "No contours detected after thresholding."

    feat_dict: dict[str, Any] = {
        "Image": image_name,
        "Mean Intensity": round(mean_val, 4),
        "Std Deviation": round(std_val, 4),
        "Variance": round(var_val, 4),
        "Min Intensity": round(min_val, 2),
        "Max Intensity": round(max_val, 2),
        "GLCM Contrast": round(contrast, 4),
        "GLCM Correlation": round(correlation, 4),
        "GLCM Energy": round(energy, 4),
        "GLCM Homogeneity": round(homogeneity, 4),
        "Image Entropy": round(entropy, 4),
        "Shape Area (px²)": area if shape_valid else "N/A",
        "Shape Perimeter (px)": perimeter if shape_valid else "N/A",
        "Aspect Ratio": aspect_ratio if shape_valid else "N/A",
        "Circularity": circularity if shape_valid else "N/A",
        "Bounding Box": bbox_str,
    }

    rows = [
        ("Intensity", "Mean Intensity", feat_dict["Mean Intensity"], "Average pixel brightness (0–255)"),
        ("Intensity", "Std Deviation", feat_dict["Std Deviation"], "Global contrast dispersion"),
        ("Intensity", "Variance", feat_dict["Variance"], "Squared intensity spread"),
        ("Intensity", "Min Intensity", feat_dict["Min Intensity"], "Darkest pixel level"),
        ("Intensity", "Max Intensity", feat_dict["Max Intensity"], "Brightest pixel level"),
        ("Texture (GLCM)", "GLCM Contrast", feat_dict["GLCM Contrast"], "Local intensity variation"),
        ("Texture (GLCM)", "GLCM Correlation", feat_dict["GLCM Correlation"], "Linear dependency of neighboring pixels"),
        ("Texture (GLCM)", "GLCM Energy", feat_dict["GLCM Energy"], "Textural uniformity / order"),
        ("Texture (GLCM)", "GLCM Homogeneity", feat_dict["GLCM Homogeneity"], "Closeness of elements to GLCM diagonal"),
        ("Texture (Info)", "Image Entropy", feat_dict["Image Entropy"], "Shannon randomness / information content (bits)"),
        ("Shape", "Area (px²)", feat_dict["Shape Area (px²)"], "Largest segmented foreground contour area"),
        ("Shape", "Perimeter (px)", feat_dict["Shape Perimeter (px)"], "Contour boundary length"),
        ("Shape", "Aspect Ratio", feat_dict["Aspect Ratio"], "Bounding box width / height"),
        ("Shape", "Circularity", feat_dict["Circularity"], "4π × Area / Perimeter² (1.0 = circle)"),
        ("Shape", "Bounding Box", feat_dict["Bounding Box"], "Enclosing rectangle coordinates"),
    ]
    df = pd.DataFrame(rows, columns=["Category", "Feature", "Value", "Description"])
    df["Value"] = df["Value"].astype(str)

    diagnostics = {
        "shape_valid": shape_valid,
        "shape_note": shape_note,
        "bbox": bbox_tuple,
        "mask": mask,
        "overlay": overlay,
        "flat_csv_df": pd.DataFrame([feat_dict]),
    }
    return feat_dict, df, diagnostics


def extract_ml_feature_vector(
    image: np.ndarray,
    img_size: int = FEATURE_IMAGE_SIZE,
    include_hog: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Extract a rich classical DIP feature vector for SVM / Random Forest classification.

    Combines (all non-deep-learning descriptors):
      - Original aspect ratio (1)
      - Intensity distribution stats on CLAHE-normalized grayscale (9)
      - GLCM texture descriptors at distances d=1, 3 across 4 angles (16)
      - Shannon entropy (1)
      - Uniform Local Binary Pattern (LBP) histogram (10)
      - Edge & gradient features: Canny density, Sobel stats, Laplacian variance (6)
      - 2D DFT radial frequency-band log-energy ratios (4)
      - Histogram of Oriented Gradients (HOG) descriptors (optional, default True)
    """
    raw_gray = to_grayscale(image)
    h0, w0 = raw_gray.shape[:2]
    orig_aspect = float(w0) / max(float(h0), 1.0)

    # Resize with letterbox-free bilinear/area for consistent spatial grid
    interp = cv2.INTER_AREA if (w0 > img_size or h0 > img_size) else cv2.INTER_CUBIC
    gray = cv2.resize(raw_gray, (img_size, img_size), interpolation=interp)

    # CLAHE normalization stabilizes exposure differences across web-scraped radiographs
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray)
    enh_f = enh.astype(np.float32)

    feats: list[float] = [orig_aspect]
    names: list[str] = ["orig_aspect_ratio"]

    # 1. Intensity stats (9)
    flat = enh_f.ravel()
    mean = float(flat.mean())
    std = float(flat.std())
    skew = float(np.mean(((flat - mean) / std) ** 3)) if std > 1e-6 else 0.0
    p10, p25, p50, p75, p90 = [float(v) for v in np.percentile(flat, [10, 25, 50, 75, 90])]
    iqr = p75 - p25
    intensity_vals = [mean, std, skew, p10, p25, p50, p75, p90, iqr]
    intensity_names = [
        "intensity_mean", "intensity_std", "intensity_skew",
        "intensity_p10", "intensity_p25", "intensity_p50",
        "intensity_p75", "intensity_p90", "intensity_iqr",
    ]
    feats.extend(intensity_vals)
    names.extend(intensity_names)

    # 2. GLCM texture features at d=1 and d=3 (2 distances × 4 props × mean/std = 16)
    quant = (enh // 8).astype(np.uint8)  # 32 gray levels -> fast & low noise
    glcm = graycomatrix(
        quant,
        distances=[1, 3],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop in ("contrast", "correlation", "energy", "homogeneity"):
        mat = graycoprops(glcm, prop)  # shape (2, 4)
        for d_idx, d_val in enumerate((1, 3)):
            feats.append(float(mat[d_idx].mean()))
            names.append(f"glcm_{prop}_d{d_val}_mean")
            feats.append(float(mat[d_idx].std()))
            names.append(f"glcm_{prop}_d{d_val}_std")

    # 3. Entropy (1)
    feats.append(float(shannon_entropy(enh)))
    names.append("shannon_entropy")

    # 4. Uniform LBP histogram (10 bins for P=8, R=1)
    lbp = local_binary_pattern(enh, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
    for i, val in enumerate(lbp_hist):
        feats.append(float(val))
        names.append(f"lbp_bin_{i}")

    # 5. Edge & gradient features (6)
    canny = cv2.Canny(enh, 50, 150)
    canny_density = float(np.mean(canny > 0))
    sx = cv2.Sobel(enh_f, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(enh_f, cv2.CV_32F, 0, 1, ksize=3)
    smag = np.sqrt(sx ** 2 + sy ** 2)
    lap_var = float(cv2.Laplacian(enh_f, cv2.CV_32F).var())
    edge_vals = [
        canny_density,
        float(smag.mean()),
        float(smag.std()),
        float(np.percentile(smag, 95)),
        float(np.mean(np.abs(sx)) / max(float(np.mean(np.abs(sy))), 1e-5)),
        lap_var,
    ]
    edge_names = [
        "canny_edge_density", "sobel_mag_mean", "sobel_mag_std",
        "sobel_mag_p95", "sobel_xy_ratio", "laplacian_var",
    ]
    feats.extend(edge_vals)
    names.extend(edge_names)

    # 6. 2D FFT radial frequency band energy ratios (4)
    f_shift = np.fft.fftshift(np.fft.fft2(enh_f))
    mag = np.log1p(np.abs(f_shift))
    total_e = float(mag.sum()) + 1e-8
    cy, cx = img_size // 2, img_size // 2
    yy, xx = np.ogrid[:img_size, :img_size]
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r_max = float(img_size) * 0.5
    bands = [(0.0, 0.12), (0.12, 0.30), (0.30, 0.60), (0.60, 1.5)]
    for b_idx, (lo, hi) in enumerate(bands):
        bmask = (rad >= lo * r_max) & (rad < hi * r_max)
        feats.append(float(mag[bmask].sum()) / total_e)
        names.append(f"fft_band_{b_idx}_ratio")

    # 7. HOG descriptors (optional; compact orientation histogram)
    if include_hog:
        hog_vec = hog(
            enh,
            orientations=8,
            pixels_per_cell=(16, 16),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        feats.extend([float(v) for v in hog_vec])
        names.extend([f"hog_{i}" for i in range(len(hog_vec))])

    vec = np.asarray(feats, dtype=np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
    return vec, names
