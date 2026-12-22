# AI-Based Intelligent Bone Fracture Detection and Classification System

**Course:** DSC4019 – Digital Image Processing  
**Program:** M.Tech Data Science (Mini-Project)  
**Approach:** Classical Digital Image Processing + Classical Machine Learning (**No Deep Learning**)  
**Platform:** Python · OpenCV · Scikit-image · Scikit-learn · Streamlit  

> **Academic Disclaimer:** This application is an academic AI research prototype and is not intended to replace professional medical diagnosis.

---

## Abstract

This project integrates classical **Digital Image Processing (DIP)** techniques with **Classical Machine Learning** (`SVM` with RBF kernel and `Random Forest Classifier`) inside an interactive dark-navy medical AI Streamlit dashboard — without using deep learning or neural networks. It audits a real 12-class bone fracture X-ray dataset (`1,725` images), implements preprocessing, spatial/frequency enhancement, histogram processing, JPEG compression, segmentation, edge detection, morphology, and engineered DIP feature extraction (**Intensity stats, GLCM texture, Shannon entropy, Uniform LBP, Canny/Sobel/Laplacian gradients, 2D DFT frequency-band energy, and HOG descriptors**).

---

## Objectives

1. Perform automated dataset inspection (format verification, corruption check, class balance, MD5 duplicate & cross-split leakage auditing).
2. Implement modular OpenCV/NumPy/Scikit-image pipelines covering preprocessing, enhancement, histogram processing, 2D DFT frequency filtering, JPEG compression, segmentation/edges, morphology, and feature extraction.
3. Measure image quality objectively with **MSE**, **PSNR**, **SSIM**, and execution time.
4. Train and fairly compare **SVM (RBF Kernel)** and **Random Forest Classifier** on unseen test data without data leakage or deep learning.
5. Deliver a polished, responsive Streamlit web dashboard with downloadable PNG, CSV, JSON, and PDF reports, ready for Streamlit Community Cloud.

---

## Dataset Description

This application automatically adapts to any `train/val/test`, `train/test`, or flat `<class_name>/` image folder structure.

Actual inspection summary of `Dataset/`:

- **Total Images:** 1,725 (1,202 train / 523 test; stratified ~70/30 split, no `val/` folder provided)
- **Classes (12 fracture sub-types; no `Normal` class):**
  Avulsion fracture, Comminuted fracture, Compression-Crush fracture, Fracture Dislocation, Greenstick fracture, Hairline Fracture, Impacted fracture, Intra-articular fracture, Longitudinal fracture, Oblique fracture, Pathological fracture, Spiral Fracture.
- **Imbalance Ratio:** 2.11× (`Intra-articular fracture`: 104 vs `Comminuted fracture`: 219)
- **Formats:** `.jpg` (1,039), `.jpeg` (475), `.png` (171), `.gif` (39, incl. 1 animated GIF), `.webp` (1)
- **Color Modes:** RGB (1,369), Grayscale `L` (222), Palette `P` (80), RGBA (54)
- **Dimensions:** Width 100–4,430 px (median 350), Height 100–6,714 px (median 356)
- **Corrupted / Zero-Byte Files:** 0 / 0
- **Duplicate & Leakage Audit:** 134 exact MD5 duplicate groups (167 extra files), including 27 cross-split train↔test overlap groups and 127 cross-class conflicting-label groups.
- **Patient IDs:** Not present in filenames; exact MD5 hash grouping (`StratifiedGroupKFold`) is used during cross-validation, and evaluation transparently reports both **Full Test** and **Leakage-Free Deduplicated Test** metrics.

> Raw dataset images are excluded from Git via `.gitignore`.

---

## Project Architecture

```text
bone_fracture_ai/
├── app.py                        # 15-section Streamlit medical AI dashboard
├── config.py                     # Central paths, theme, model specs & constants
├── requirements.txt              # Lightweight CPU dependencies (no PyTorch/TF)
├── README.md                     # Academic & deployment documentation
├── .gitignore
├── .streamlit/config.toml        # Dark navy theme configuration
├── modules/
│   ├── dataset_loader.py         # Dynamic discovery, MD5 audit & leakage-aware splitting
│   ├── preprocessing.py          # Universal PIL loader, validation, resize, norm & MSE/PSNR/SSIM
│   ├── enhancement.py            # 8 OpenCV enhancement methods with timing
│   ├── histogram.py              # Grayscale/RGB histograms, CDF & CLAHE comparison
│   ├── frequency_analysis.py     # 2D DFT, LP/HP filters, inverse DFT & JPEG demo
│   ├── segmentation.py           # Binary, Adaptive, Otsu, Canny, Sobel & contours
│   ├── morphology.py             # Erosion, Dilation, Opening & Closing
│   ├── feature_extraction.py     # Intensity, GLCM, Entropy, LBP, Edges, FFT & HOG features
│   ├── classification.py         # Model registry & inference service
│   ├── evaluation.py             # Metrics, ROC, confusion matrix, CV & feature importance
│   └── report_generator.py       # Dynamic PDF, CSV & JSON report exports
├── models/
│   ├── model_utils.py            # SVM (RBF+PCA) & Random Forest pipelines + joblib IO
│   ├── train_model.py            # CLI & UI training + StratifiedGroupKFold CV + test eval
│   └── predict.py                # Single-image inference engine
├── saved_models/                 # Trained .joblib model bundles & class_map.json
├── outputs/                      # Dataset summary, CV results & evaluation metrics JSON
├── assets/
└── screenshots/
```

---

## Actual Model Evaluation Results (Unseen Test Set)

> Random guessing baseline across 12 classes: **8.33% accuracy** (`AUC = 0.500`).  
> Features extracted per image: **1,615 classical DIP features** (Aspect ratio, Intensity stats, GLCM texture `d=1,3`, Shannon entropy, Uniform LBP, Canny/Sobel/Laplacian gradients, 2D DFT frequency-band energy ratios, and HOG descriptors).

| Model | 5-Fold CV Acc | Full Test Acc (N=523) | Prec (W) | Rec (W) | F1 (W) | Macro ROC-AUC | Leakage-Free Acc (N=495) | Model Size | Train Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SVM (RBF Kernel + PCA-120)** | **44.83% ± 2.81%** | **40.92%** | **40.50%** | **40.92%** | **39.47%** | **0.7932** | **42.83%** (`AUC 0.7998`) | 1.40 MB | 19.1 s |
| **Random Forest (300 trees)** | 40.93% ± 3.21% | 38.81% | 38.46% | 38.81% | 36.71% | 0.7662 | 40.81% (`AUC 0.7801`) | 6.60 MB | 59.1 s |

*Note:* Removing the 28 test images whose exact MD5 hash also appeared in `train/` *increased* accuracy by ~2% on both models because many duplicated files in this multi-source dataset carry conflicting class labels.

---

## Windows Local Setup & Execution

Open PowerShell inside `bone_fracture_ai/`:

```powershell
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install lightweight CPU dependencies (no deep learning libraries)
pip install --upgrade pip
pip install -r requirements.txt

# 4. Train both SVM (RBF Kernel) and Random Forest classifiers
python models/train_model.py --model both

# 5. Launch the Streamlit application
streamlit run app.py
```

The application opens locally at `http://localhost:8501`.

---

## Deployment on Streamlit Community Cloud

1. Push `bone_fracture_ai/` (source code, `requirements.txt`, `.streamlit/config.toml`, `outputs/*.json`, and `saved_models/*.joblib`) to a GitHub repository.
2. Do **not** push the `Dataset/` directory or `.venv/`.
3. Visit [https://share.streamlit.io/](https://share.streamlit.io/) and sign in with GitHub.
4. Click **Create app** → choose repository, branch (`main`), and main file path (`app.py`).
5. Click **Deploy!** and verify upload, DIP processing tabs, and classical ML inference on the live URL.

---

## Limitations

- Academic research prototype only; **not** a certified diagnostic device.
- Multi-source dataset lacks a `Normal` bone class and structured patient identifiers.
- Exact duplicate images with conflicting labels exist in the raw dataset, capping achievable multiclass accuracy honestly.
- Thresholding, edge detection, and morphology visualize contrast discontinuities and do **not** diagnose fractures independently.

## Future Enhancements

- Add a verified `Normal` (healthy bone) radiograph class for binary screening + fracture sub-type classification.
- Curate DICOM studies with verified patient IDs and radiologist-adjudicated labels.
- Add Gabor filter banks, Hu moments, and Wavelet (DWT) texture descriptors for richer classical feature engineering.
