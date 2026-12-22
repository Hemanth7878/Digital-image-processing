"""Image loading, validation, preprocessing, and image quality metrics."""
from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from skimage.metrics import structural_similarity as skimage_ssim


def load_image_universal(source: str | Path | io.BytesIO | bytes) -> Image.Image:
    """Load an image reliably across Windows paths, JPG/JPEG/PNG/BMP/GIF/WEBP.

    Handles EXIF orientation, palette ('P'), grayscale ('L'), RGBA, CMYK, and
    multi-frame GIFs (extracts the first frame) without failing on cv2.imread.
    """
    if isinstance(source, (bytes, bytearray)):
        bio = io.BytesIO(source)
        img = Image.open(bio)
    else:
        img = Image.open(source)

    # For animated GIFs / multi-page files, take frame 0
    if getattr(img, "n_frames", 1) > 1:
        img.seek(0)

    img = ImageOps.exif_transpose(img)
    # Preserve original mode information before caller converts if desired
    img.load()
    return img


def validate_uploaded_image(
    file_bytes: bytes,
    filename: str,
    allowed_extensions: list[str] | None = None,
    min_dim: int = 32,
    max_dim: int = 10000,
    max_mb: float = 25.0,
) -> tuple[bool, str, dict[str, Any]]:
    """Validate uploaded image bytes, extension, file size, and dimensions."""
    if allowed_extensions is None:
        allowed_extensions = ["jpg", "jpeg", "png", "bmp"]

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in {e.lower().lstrip(".") for e in allowed_extensions}:
        return (
            False,
            f"Unsupported format '.{ext}'. Allowed formats: {', '.join(e.upper() for e in allowed_extensions)}.",
            {},
        )

    size_bytes = len(file_bytes)
    if size_bytes == 0:
        return False, "Uploaded file is empty (0 bytes).", {}
    if size_bytes > max_mb * 1024 * 1024:
        return False, f"File exceeds the maximum limit of {max_mb:.0f} MB.", {}

    try:
        pil_img = load_image_universal(file_bytes)
        w, h = pil_img.size
        if w < min_dim or h < min_dim:
            return (
                False,
                f"Image dimensions ({w}×{h}) are too small. Minimum required is {min_dim}×{min_dim} px.",
                {},
            )
        if w > max_dim or h > max_dim:
            return (
                False,
                f"Image dimensions ({w}×{h}) exceed the safe limit of {max_dim}×{max_dim} px.",
                {},
            )
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, f"Invalid or corrupted image file: {exc}", {}

    meta = extract_image_metadata(pil_img, filename=filename, file_size_bytes=size_bytes)
    return True, "Valid X-ray image.", meta


def pil_to_rgb_array(pil_img: Image.Image) -> np.ndarray:
    """Convert any PIL Image mode (L, P, RGBA, CMYK, I;16, RGB) into uint8 RGB array."""
    if pil_img.mode == "RGB":
        return np.array(pil_img, dtype=np.uint8)
    if pil_img.mode in ("I;16", "I", "F"):
        arr = np.array(pil_img, dtype=np.float32)
        arr_min, arr_max = float(arr.min()), float(arr.max())
        if arr_max > arr_min:
            arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
        else:
            arr = np.zeros_like(arr)
        gray = arr.astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    if pil_img.mode == "P" and "transparency" in pil_img.info:
        pil_img = pil_img.convert("RGBA")
    if pil_img.mode == "RGBA":
        background = Image.new("RGB", pil_img.size, (0, 0, 0))
        background.paste(pil_img, mask=pil_img.split()[-1])
        return np.array(background, dtype=np.uint8)
    return np.array(pil_img.convert("RGB"), dtype=np.uint8)


def extract_image_metadata(
    pil_img: Image.Image,
    filename: str = "image",
    file_size_bytes: int | None = None,
) -> dict[str, Any]:
    """Return structured metadata describing an image."""
    arr = pil_to_rgb_array(pil_img)
    w, h = pil_img.size
    orig_mode = pil_img.mode
    orig_channels = len(pil_img.getbands()) if pil_img.getbands() else arr.shape[2]
    gray = to_grayscale(arr)
    is_visually_gray = bool(np.allclose(arr[..., 0], arr[..., 1], atol=2) and np.allclose(arr[..., 1], arr[..., 2], atol=2))
    return {
        "filename": filename,
        "format": (pil_img.format or Path(filename).suffix.lstrip(".")).upper(),
        "width": w,
        "height": h,
        "resolution": f"{w} × {h} px",
        "aspect_ratio": round(w / max(h, 1), 3),
        "mode": orig_mode,
        "channels": orig_channels,
        "visually_grayscale": is_visually_gray,
        "file_size_bytes": file_size_bytes,
        "file_size_kb": round(file_size_bytes / 1024, 2) if file_size_bytes is not None else None,
        "dtype": str(arr.dtype),
        "min_intensity": int(gray.min()),
        "max_intensity": int(gray.max()),
        "mean_intensity": round(float(gray.mean()), 2),
        "std_intensity": round(float(gray.std()), 2),
    }


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert RGB/BGR/RGBA numpy image to 2D uint8 grayscale."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.shape[2] == 1:
        return image[:, :, 0].astype(np.uint8)
    if image.shape[2] == 4:
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY)


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Ensure image is a 3-channel uint8 RGB array."""
    if image.ndim == 2:
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0].astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGBA2RGB)
    return image.astype(np.uint8)


def resize_image(
    image: np.ndarray,
    width: int,
    height: int,
    keep_aspect: bool = False,
) -> np.ndarray:
    """Resize image with optional aspect-ratio preserving letterboxing."""
    h0, w0 = image.shape[:2]
    width = max(int(width), 16)
    height = max(int(height), 16)
    interp = cv2.INTER_AREA if (width < w0 or height < h0) else cv2.INTER_CUBIC

    if not keep_aspect:
        return cv2.resize(image, (width, height), interpolation=interp)

    scale = min(width / w0, height / h0)
    new_w = max(int(round(w0 * scale)), 1)
    new_h = max(int(round(h0 * scale)), 1)
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    if image.ndim == 2:
        canvas = np.zeros((height, width), dtype=image.dtype)
    else:
        canvas = np.zeros((height, width, image.shape[2]), dtype=image.dtype)
    y_off = (height - new_h) // 2
    x_off = (width - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def normalize_image(image: np.ndarray, method: str = "minmax") -> tuple[np.ndarray, np.ndarray]:
    """Normalize pixel values.

    Returns (float_normalized_array, display_uint8_array).
    """
    arr = image.astype(np.float32)
    if method == "scale_01":
        norm = arr / 255.0
        disp = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    elif method == "zscore":
        mean = float(arr.mean())
        std = float(arr.std())
        if std < 1e-6:
            norm = np.zeros_like(arr)
            disp = np.zeros_like(image, dtype=np.uint8)
        else:
            norm = (arr - mean) / std
            # Map z-score [-3, 3] to [0, 255] for display
            disp = np.clip(((norm + 3.0) / 6.0) * 255.0, 0, 255).astype(np.uint8)
    else:  # minmax
        mn, mx = float(arr.min()), float(arr.max())
        if mx - mn < 1e-6:
            norm = np.zeros_like(arr)
            disp = np.zeros_like(image, dtype=np.uint8)
        else:
            norm = (arr - mn) / (mx - mn)
            disp = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return norm, disp


def remove_noise(image: np.ndarray, method: str = "gaussian", strength: int = 5) -> np.ndarray:
    """Apply basic noise removal during preprocessing."""
    k = max(3, int(strength) | 1)  # odd kernel >= 3
    if method == "median":
        return cv2.medianBlur(image.astype(np.uint8), k)
    if method == "bilateral":
        return cv2.bilateralFilter(image.astype(np.uint8), d=k, sigmaColor=50, sigmaSpace=50)
    if method == "nlm":
        img_u8 = image.astype(np.uint8)
        h_val = max(3, int(strength) * 2)
        if img_u8.ndim == 2:
            return cv2.fastNlMeansDenoising(img_u8, None, h=h_val, templateWindowSize=7, searchWindowSize=21)
        return cv2.fastNlMeansDenoisingColored(img_u8, None, h=h_val, hColor=h_val, templateWindowSize=7, searchWindowSize=21)
    # Default: Gaussian
    return cv2.GaussianBlur(image.astype(np.uint8), (k, k), 0)


def preprocess_pipeline(
    rgb_image: np.ndarray,
    convert_gray: bool = True,
    output_rgb: bool = False,
    target_width: int | None = 512,
    target_height: int | None = 512,
    keep_aspect: bool = True,
    normalize_method: str = "minmax",
    denoise_method: str = "none",
    denoise_strength: int = 5,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any]]:
    """Run configurable preprocessing steps and return image, float array, time(ms), info."""
    t0 = time.perf_counter()
    img = to_rgb(rgb_image)
    steps: list[str] = []

    if convert_gray:
        img = to_grayscale(img)
        steps.append("RGB → Grayscale")
        if output_rgb:
            img = to_rgb(img)
            steps.append("Grayscale → RGB")
    else:
        steps.append("Kept RGB")

    if target_width and target_height:
        img = resize_image(img, target_width, target_height, keep_aspect=keep_aspect)
        mode_lbl = "letterbox" if keep_aspect else "stretch"
        steps.append(f"Resize to {target_width}×{target_height} ({mode_lbl})")

    if denoise_method and denoise_method != "none":
        img = remove_noise(img, method=denoise_method, strength=denoise_strength)
        steps.append(f"Noise Removal ({denoise_method.title()}, k={max(3, int(denoise_strength)|1)})")

    if normalize_method and normalize_method != "none":
        norm_arr, img = normalize_image(img, method=normalize_method)
        steps.append(f"Normalize ({normalize_method})")
    else:
        norm_arr = img.astype(np.float32) / 255.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    info = {
        "steps": steps,
        "output_shape": list(img.shape),
        "processing_time_ms": round(elapsed_ms, 2),
        "norm_min": round(float(norm_arr.min()), 4),
        "norm_max": round(float(norm_arr.max()), 4),
        "norm_mean": round(float(norm_arr.mean()), 4),
        "norm_std": round(float(norm_arr.std()), 4),
    }
    return img, norm_arr, elapsed_ms, info


def compute_image_quality_metrics(reference: np.ndarray, processed: np.ndarray) -> dict[str, Any]:
    """Compute MSE, PSNR, and SSIM between two images after aligning shape & channels."""
    ref_g = to_grayscale(reference).astype(np.float64)
    proc_g = to_grayscale(processed)
    resized_warning = False

    if ref_g.shape != proc_g.shape:
        proc_g = cv2.resize(proc_g, (ref_g.shape[1], ref_g.shape[0]), interpolation=cv2.INTER_LINEAR)
        resized_warning = True

    proc_g_f = proc_g.astype(np.float64)
    mse = float(np.mean((ref_g - proc_g_f) ** 2))
    if mse == 0.0:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10((255.0 ** 2) / mse))

    min_side = min(ref_g.shape[0], ref_g.shape[1])
    win_size = min(7, min_side if min_side % 2 == 1 else min_side - 1)
    win_size = max(3, win_size)
    ssim_val = float(
        skimage_ssim(ref_g.astype(np.uint8), proc_g.astype(np.uint8), data_range=255, win_size=win_size)
    )

    return {
        "mse": round(mse, 4),
        "psnr": round(psnr, 2) if np.isfinite(psnr) else float("inf"),
        "ssim": round(ssim_val, 4),
        "identical": mse == 0.0,
        "dimensions_aligned": resized_warning,
        "shape": list(ref_g.shape),
    }


def array_to_png_bytes(image: np.ndarray) -> bytes:
    """Encode a numpy image array (uint8 grayscale or RGB) as PNG bytes for download."""
    arr = np.clip(image, 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()
