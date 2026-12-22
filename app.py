"""AI-Based Intelligent Bone Fracture Detection and Classification System.

Course: DSC4019 - Digital Image Processing
Streamlit Web Application (Dark Navy & Blue Medical AI Dashboard)
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_SHORT_TITLE,
    APP_TITLE,
    COURSE_CODE,
    DATASET_DIR,
    DEFAULT_MODEL_SPECS,
    MEDICAL_DISCLAIMER,
    MODEL_COMPARISON_PATH,
    NAV_SECTIONS,
    THEME,
    UPLOAD_IMAGE_EXTENSIONS,
)
from models.predict import list_available_models
from modules.classification import (
    classify_xray,
    get_all_loaded_metrics,
    get_model_cv_summary,
    get_model_registry_status,
)
from modules.dataset_loader import (
    detect_dataset_structure,
    load_cached_summary,
    sample_images_by_class,
    scan_dataset,
)
from modules.enhancement import (
    ENHANCEMENT_METHODS,
    apply_all_enhancements_summary,
    apply_clahe,
    run_enhancement,
)
from modules.evaluation import (
    load_json_if_exists,
    plot_confusion_matrix,
    plot_cv_scores,
    plot_feature_importance,
    plot_roc_curves,
    report_dict_to_dataframe,
)
from modules.feature_extraction import extract_features
from modules.frequency_analysis import (
    apply_frequency_filter,
    demonstrate_jpeg_compression,
)
from modules.histogram import (
    plot_grayscale_histogram,
    plot_histogram_comparison,
    plot_rgb_histogram,
    run_full_histogram_analysis,
)
from modules.morphology import apply_morphology
from modules.preprocessing import (
    array_to_png_bytes,
    compute_image_quality_metrics,
    extract_image_metadata,
    load_image_universal,
    pil_to_rgb_array,
    preprocess_pipeline,
    to_grayscale,
    to_rgb,
    validate_uploaded_image,
)
from modules.report_generator import dict_to_json_bytes, generate_pdf_report
from modules.segmentation import run_all_segmentation

# ---------------------------------------------------------------------------
# Page config & Custom Medical AI Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.stApp {{
    background: radial-gradient(circle at 12% 8%, #0E1F47 0%, {THEME['bg_primary']} 48%, #040914 100%);
    color: {THEME['text_primary']};
}}

section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #071128 0%, #0A1838 60%, #060E22 100%);
    border-right: 1px solid {THEME['border']};
}}

.hero-banner {{
    background: linear-gradient(135deg, #0C214A 0%, #0E316A 55%, #0B1B3B 100%);
    border: 1px solid #2856A3;
    border-radius: 16px;
    padding: 26px 30px;
    margin-bottom: 22px;
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.35);
}}
.hero-badge {{
    display: inline-block;
    background: rgba(0, 212, 255, 0.14);
    border: 1px solid rgba(0, 212, 255, 0.45);
    color: {THEME['accent_secondary']};
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 10px;
}}
.hero-title {{
    font-size: 1.9rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0 0 6px 0;
    line-height: 1.2;
}}
.hero-sub {{
    color: #CBD5E1;
    font-size: 0.96rem;
    margin: 0;
}}

.kpi-card {{
    background: linear-gradient(160deg, {THEME['bg_card']} 0%, #0A152C 100%);
    border: 1px solid {THEME['border']};
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.25);
    margin-bottom: 12px;
}}
.kpi-label {{
    color: {THEME['text_secondary']};
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}}
.kpi-value {{
    color: #FFFFFF;
    font-size: 1.6rem;
    font-weight: 700;
    line-height: 1.15;
}}
.kpi-hint {{
    color: {THEME['accent_secondary']};
    font-size: 0.76rem;
    margin-top: 5px;
}}

.info-card {{
    background: {THEME['bg_card']};
    border: 1px solid {THEME['border']};
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
}}
.disclaimer-box {{
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.5);
    border-left: 4px solid {THEME['accent_warning']};
    border-radius: 10px;
    padding: 12px 16px;
    color: #FDE68A;
    font-size: 0.86rem;
    margin: 12px 0 18px 0;
}}
.pred-card {{
    background: linear-gradient(135deg, #0D2954 0%, #0A1F40 100%);
    border: 1px solid {THEME['accent_secondary']};
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 16px;
    box-shadow: 0 8px 28px rgba(0, 212, 255, 0.12);
}}
.step-pill {{
    background: #0D1E3E;
    border: 1px solid #244B8A;
    border-radius: 10px;
    padding: 12px 14px;
    text-align: center;
    height: 100%;
}}
.sidebar-brand {{
    padding: 6px 4px 12px 4px;
    border-bottom: 1px solid {THEME['border']};
    margin-bottom: 10px;
}}
.section-header {{
    font-size: 1.45rem;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 4px;
}}
.section-desc {{
    color: {THEME['text_secondary']};
    font-size: 0.9rem;
    margin-bottom: 18px;
}}
div[data-testid="stMetric"] {{
    background: {THEME['bg_card']};
    border: 1px solid {THEME['border']};
    padding: 12px 16px;
    border-radius: 12px;
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "active_image": None,
    "active_image_meta": None,
    "active_image_name": None,
    "processed_image": None,
    "latest_features": None,
    "latest_features_df": None,
    "latest_prediction": None,
    "dataset_summary": None,
    "nav_section": "Home Dashboard",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

if st.session_state["dataset_summary"] is None:
    st.session_state["dataset_summary"] = load_cached_summary()

# ---------------------------------------------------------------------------
# Helper UI components
# ---------------------------------------------------------------------------
def kpi_card(label: str, value: str, hint: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-hint">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, description: str) -> None:
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-desc">{description}</div>', unsafe_allow_html=True)


def show_disclaimer(extra_text: str | None = None) -> None:
    txt = MEDICAL_DISCLAIMER if not extra_text else f"{MEDICAL_DISCLAIMER} {extra_text}"
    st.markdown(f'<div class="disclaimer-box">⚠️ <strong>Academic Notice:</strong> {txt}</div>', unsafe_allow_html=True)


def load_sample_selector(key_prefix: str = "sample") -> None:
    """Allow loading a real sample X-ray from local dataset when available."""
    samples = sample_images_by_class(DATASET_DIR, split="test", max_per_class=1)
    if not samples:
        samples = sample_images_by_class(DATASET_DIR, split="train", max_per_class=1)
    if not samples:
        return
    options = [f"{s['class_name']} — {s['filename']}" for s in samples]
    with st.expander("📂 Or load a sample X-ray from the local dataset"):
        c1, c2 = st.columns([3, 1])
        chosen = c1.selectbox("Select sample image", options, key=f"{key_prefix}_sel")
        if c2.button("Load Sample", key=f"{key_prefix}_btn", type="secondary", width="stretch"):
            idx = options.index(chosen)
            p = Path(samples[idx]["path"])
            try:
                raw_bytes = p.read_bytes()
                pil_img = load_image_universal(raw_bytes)
                rgb = pil_to_rgb_array(pil_img)
                meta = extract_image_metadata(pil_img, filename=p.name, file_size_bytes=len(raw_bytes))
                meta["true_class"] = samples[idx]["class_name"]
                st.session_state["active_image"] = rgb
                st.session_state["active_image_meta"] = meta
                st.session_state["active_image_name"] = p.name
                st.session_state["processed_image"] = rgb
                st.session_state["latest_prediction"] = None
                st.success(f"Loaded sample `{p.name}` (Label: {samples[idx]['class_name']}).")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not load sample image: {exc}")


def ensure_active_image(page_key: str) -> tuple[np.ndarray, dict[str, Any]] | tuple[None, None]:
    """Check for active X-ray or offer inline upload / sample loader."""
    if st.session_state["active_image"] is not None:
        rgb = st.session_state["active_image"]
        meta = st.session_state["active_image_meta"] or {}
        st.caption(
            f"Active X-ray: **{meta.get('filename', 'image')}** "
            f"({meta.get('resolution', '')}, Mode: {meta.get('mode', '')})"
            + (f" · Dataset label: `{meta['true_class']}`" if meta.get("true_class") else "")
        )
        return rgb, meta

    st.info("No X-ray image loaded yet. Upload one below or visit **Upload X-ray Image**.")
    up = st.file_uploader(
        "Quick Upload Bone X-ray (JPG, JPEG, PNG, BMP)",
        type=UPLOAD_IMAGE_EXTENSIONS,
        key=f"{page_key}_quick_up",
    )
    if up is not None:
        data = up.getvalue()
        ok, msg, meta = validate_uploaded_image(data, up.name, allowed_extensions=UPLOAD_IMAGE_EXTENSIONS)
        if not ok:
            st.error(msg)
        else:
            pil_img = load_image_universal(data)
            rgb = pil_to_rgb_array(pil_img)
            st.session_state["active_image"] = rgb
            st.session_state["active_image_meta"] = meta
            st.session_state["active_image_name"] = up.name
            st.session_state["processed_image"] = rgb
            st.rerun()
    load_sample_selector(key_prefix=f"{page_key}_smp")
    return None, None


def style_plotly_dark(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#F1F5F9", size=15)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=THEME["bg_secondary"],
        font=dict(color="#CBD5E1", family="Inter"),
        height=height,
        margin=dict(l=40, r=25, t=50, b=45),
        xaxis=dict(gridcolor="#1E3A6E", zerolinecolor="#1E3A6E"),
        yaxis=dict(gridcolor="#1E3A6E", zerolinecolor="#1E3A6E"),
    )
    return fig


def close_fig(fig: plt.Figure) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
NAV_ICONS = {
    "Home Dashboard": "🏠",
    "Dataset Overview": "📊",
    "Upload X-ray Image": "📤",
    "Image Preprocessing": "⚙️",
    "Image Enhancement": "✨",
    "Histogram Analysis": "📈",
    "Frequency Domain Analysis": "🌊",
    "Segmentation and Edge Detection": "🔍",
    "Morphological Operations": "🧩",
    "Feature Extraction": "🧬",
    "AI Fracture Classification": "🤖",
    "Model Training": "🏋️",
    "Model Evaluation": "📉",
    "Results and Reports": "📄",
    "About the Project": "ℹ️",
}

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div style="font-size:1.18rem;font-weight:800;color:#FFFFFF;">🦴 {APP_SHORT_TITLE}</div>
            <div style="font-size:0.74rem;color:{THEME['accent_secondary']};font-weight:600;margin-top:2px;">
                {COURSE_CODE}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        NAV_SECTIONS,
        format_func=lambda s: f"{NAV_ICONS.get(s, '•')}  {s}",
        label_visibility="collapsed",
        key="nav_radio",
    )

    st.divider()
    avail_models = list_available_models()
    ds_exists = DATASET_DIR is not None and DATASET_DIR.exists()
    active_name = st.session_state["active_image_name"] or "None loaded"
    st.markdown(
        f"""
        <div style="font-size:0.78rem;color:#94A3B8;line-height:1.8;">
            <strong style="color:#E2E8F0;">System Status</strong><br/>
            Dataset: {'🟢 Connected' if ds_exists else '🟡 Cloud / Not local'}<br/>
            Models Ready: <strong style="color:#00D4FF;">{len(avail_models)} / {len(DEFAULT_MODEL_SPECS)}</strong><br/>
            Active X-ray: <span style="color:#E2E8F0;">{active_name[:22]}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 1. Home Dashboard
# ---------------------------------------------------------------------------
if page == "Home Dashboard":
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{COURSE_CODE} · M.Tech Data Science Mini-Project</div>
            <div class="hero-title">🦴 {APP_TITLE}</div>
            <p class="hero-sub">
                End-to-end Digital Image Processing workbench paired with Classical Machine Learning (SVM with RBF Kernel &amp; Random Forest)
                using GLCM, LBP, HOG, Intensity, Edge, and 2D FFT features — zero deep learning required.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = st.session_state["dataset_summary"]
    reg_rows = get_model_registry_status()
    trained_count = sum(1 for r in reg_rows if r["Trained"])
    best_acc = max((r["Test Accuracy (%)"] for r in reg_rows if r["Test Accuracy (%)"] is not None), default=None)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card(
            "Dataset Images",
            f"{summary['total_images']:,}" if summary else ("Local Ready" if ds_exists else "Cloud Mode"),
            f"{', '.join(summary['splits_found'])}" if summary else "Run Dataset Overview scan",
        )
    with c2:
        kpi_card(
            "Target Classes",
            str(summary["num_classes"]) if summary else "—",
            summary["task_type"] if summary else "Auto-detected from dataset",
        )
    with c3:
        kpi_card(
            "Trained AI Models",
            f"{trained_count} / {len(DEFAULT_MODEL_SPECS)}",
            f"Best Test Acc: {best_acc:.2f}%" if best_acc is not None else "Train in Model Training",
        )
    with c4:
        kpi_card(
            "Active X-ray",
            "Loaded" if st.session_state["active_image"] is not None else "None",
            st.session_state["active_image_name"][:24] if st.session_state["active_image_name"] else "Upload an X-ray to begin",
        )

    st.markdown("### 🔄 End-to-End Processing & AI Pipeline")
    steps = [
        ("1. Acquire", "Upload JPG / PNG / BMP X-ray & validate"),
        ("2. Preprocess", "Grayscale, resize, normalize & denoise"),
        ("3. DIP Analysis", "CLAHE, Histogram, 2D FFT, Edges & Morphology"),
        ("4. Features", "Intensity, GLCM, LBP, FFT & HOG vectors"),
        ("5. Classical ML", "SVM (RBF Kernel) & Random Forest"),
        ("6. Reports", "Metrics, ROC, confusion matrix & PDF export"),
    ]
    scols = st.columns(6)
    for col, (t, d) in zip(scols, steps):
        with col:
            st.markdown(
                f'<div class="step-pill"><div style="color:{THEME["accent_secondary"]};font-weight:700;font-size:0.86rem;">{t}</div>'
                f'<div style="color:#CBD5E1;font-size:0.74rem;margin-top:4px;">{d}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### 🧠 Model Registry Summary")
    reg_df = pd.DataFrame(reg_rows)[["Model", "Trained", "Input Size", "Model Size (MB)", "Test Accuracy (%)", "Weighted F1 (%)"]]
    st.dataframe(reg_df, width="stretch", hide_index=True)

    load_sample_selector(key_prefix="home_smp")
    show_disclaimer()

# ---------------------------------------------------------------------------
# 2. Dataset Overview
# ---------------------------------------------------------------------------
elif page == "Dataset Overview":
    section_title(
        "Dataset Overview & Integrity Audit",
        "Dynamic inspection of folder layout, class balance, image formats, corruption checks, exact MD5 duplicates, and data leakage.",
    )

    col_btn, col_info = st.columns([1, 3])
    if col_btn.button("🔄 Rescan Local Dataset", type="primary", width="stretch"):
        if DATASET_DIR is None:
            st.warning("Local dataset directory not found. Place `Dataset/` beside the project or set `BONE_FRACTURE_DATASET_DIR`.")
        else:
            with st.spinner("Scanning all images, verifying integrity, and computing MD5 hashes..."):
                res = scan_dataset(DATASET_DIR, save_summary=True)
                if "summary" in res:
                    st.session_state["dataset_summary"] = res["summary"]
                    st.success("Dataset audit completed and cached!")
                    st.rerun()
                else:
                    st.error(res.get("error", "Dataset scan failed."))

    summary = st.session_state["dataset_summary"]
    if not summary:
        st.info(
            "No cached dataset summary found and no local dataset is attached in this environment. "
            "On Streamlit Community Cloud, you can still use every DIP module and AI inference page by uploading X-ray images."
        )
    else:
        col_info.caption(f"Source path: `{summary.get('root', 'Cached summary')}` · Mode: `{summary.get('structure_mode')}`")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Total Images", f"{summary['total_images']:,}", f"Splits: {', '.join(summary['splits_found'])}")
        with c2:
            kpi_card("Classes", str(summary["num_classes"]), f"Imbalance ratio: {summary['imbalance_ratio']}×")
        with c3:
            kpi_card("Corrupted / 0-Byte", f"{summary['corrupted_count']} / {summary['zero_byte_count']}", f"Animated GIFs: {summary.get('animated_gif_count', 0)}")
        with c4:
            kpi_card("MD5 Dup Groups", str(summary["dup_groups_count"]), f"Cross-split: {summary['cross_split_dup_groups']} · Cross-class: {summary['cross_class_dup_groups']}")

        if not summary.get("has_normal_class", True):
            st.info(
                "📌 **Dataset Note:** This dataset contains **fracture sub-types only** (no `Normal` / healthy bone class). "
                "The model therefore performs **multiclass fracture-type classification** across the detected categories."
            )

        dist_df = pd.DataFrame(summary["class_distribution"])
        tab_dist, tab_fmt, tab_audit, tab_samples = st.tabs(
            ["📊 Class Distribution", "🗂️ Formats & Dimensions", "🛡️ Leakage & Duplicate Audit", "🖼️ Sample Gallery"]
        )

        with tab_dist:
            fig = px.bar(
                dist_df,
                x="Class",
                y=[c for c in ["Train", "Val", "Test", "All (Unsplit)"] if dist_df[c].sum() > 0],
                barmode="stack",
                color_discrete_sequence=["#2E8BFF", "#00D4FF", "#10B981", "#F59E0B"],
            )
            style_plotly_dark(fig, "Image Count per Class by Split", height=440)
            fig.update_layout(xaxis_tickangle=-35, legend_title_text="Split")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(dist_df, width="stretch", hide_index=True)

        with tab_fmt:
            cf1, cf2 = st.columns(2)
            ext_df = pd.DataFrame(list(summary["extensions"].items()), columns=["Format", "Count"]).sort_values("Count", ascending=False)
            mode_df = pd.DataFrame(list(summary["color_modes"].items()), columns=["Color Mode", "Count"]).sort_values("Count", ascending=False)
            with cf1:
                fig_e = px.pie(ext_df, names="Format", values="Count", hole=0.45, color_discrete_sequence=px.colors.sequential.Blues_r)
                style_plotly_dark(fig_e, "File Format Distribution", height=340)
                st.plotly_chart(fig_e, width="stretch")
            with cf2:
                fig_m = px.bar(mode_df, x="Color Mode", y="Count", color="Color Mode", color_discrete_sequence=["#00D4FF", "#2E8BFF", "#10B981", "#F59E0B"])
                style_plotly_dark(fig_m, "PIL Color Modes Detected", height=340)
                st.plotly_chart(fig_m, width="stretch")

            ws, hs = summary["width_stats"], summary["height_stats"]
            st.markdown(
                f"**Resolution Summary:** Width min `{ws['min']}` / median `{ws['median']}` / max `{ws['max']}` px &nbsp;|&nbsp; "
                f"Height min `{hs['min']}` / median `{hs['median']}` / max `{hs['max']}` px"
            )
            if summary.get("animated_gifs"):
                st.warning(f"Animated GIF detected (frame 0 extracted automatically): `{summary['animated_gifs']}`")

        with tab_audit:
            st.markdown(f"**Patient-Level Grouping Check:** {summary['patient_id_note']}")
            if summary["cross_split_dup_groups"] > 0 or summary["cross_class_dup_groups"] > 0:
                st.warning(
                    f"⚠️ Found **{summary['dup_groups_count']} exact MD5 duplicate groups** "
                    f"({summary['extra_dup_files']} extra files), including **{summary['cross_split_dup_groups']} cross-split groups** "
                    f"({summary.get('leaked_test_file_count', 0)} test files overlapping train) and "
                    f"**{summary['cross_class_dup_groups']} cross-class conflicting-label groups**. "
                    "Our training pipeline groups hashes during train/val splitting, optionally drops conflicting train labels, "
                    "and reports **both Full Test and Leakage-Free Test metrics**."
                )
            if summary.get("cross_split_examples"):
                st.markdown("**Sample Cross-Split Duplicates (Train ↔ Test):**")
                st.dataframe(pd.DataFrame(summary["cross_split_examples"]), width="stretch", hide_index=True)
            if summary.get("cross_class_examples"):
                st.markdown("**Sample Cross-Class Conflicting Labels:**")
                st.dataframe(pd.DataFrame(summary["cross_class_examples"]), width="stretch", hide_index=True)

        with tab_samples:
            samples = sample_images_by_class(DATASET_DIR, split="train", max_per_class=1)
            if not samples:
                st.info("Local dataset images are not accessible in this deployment to preview thumbnails.")
            else:
                cols = st.columns(4)
                for i, s in enumerate(samples):
                    with cols[i % 4]:
                        try:
                            im = pil_to_rgb_array(load_image_universal(s["path"]))
                            st.image(im, caption=s["class_name"], width="stretch")
                        except Exception:
                            st.caption(f"{s['class_name']} (preview failed)")

        st.download_button(
            "📥 Download Dataset Summary (JSON)",
            data=dict_to_json_bytes(summary),
            file_name="dataset_summary.json",
            mime="application/json",
        )

# ---------------------------------------------------------------------------
# 3. Upload X-ray Image
# ---------------------------------------------------------------------------
elif page == "Upload X-ray Image":
    section_title(
        "Upload Bone X-ray Image",
        "Upload and validate JPG, JPEG, PNG, or BMP radiographs. The uploaded image becomes active across all DIP and AI pages.",
    )

    uploaded = st.file_uploader(
        "Choose a bone X-ray image",
        type=UPLOAD_IMAGE_EXTENSIONS,
        help="Supported formats: JPG, JPEG, PNG, BMP (max 25 MB).",
    )
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        ok, msg, meta = validate_uploaded_image(raw_bytes, uploaded.name, allowed_extensions=UPLOAD_IMAGE_EXTENSIONS)
        if not ok:
            st.error(f"❌ Validation failed: {msg}")
        else:
            pil_img = load_image_universal(raw_bytes)
            rgb = pil_to_rgb_array(pil_img)
            st.session_state["active_image"] = rgb
            st.session_state["active_image_meta"] = meta
            st.session_state["active_image_name"] = uploaded.name
            st.session_state["processed_image"] = rgb
            st.session_state["latest_prediction"] = None
            st.success(f"✅ {msg} Image `{uploaded.name}` is now active across the dashboard.")

    load_sample_selector(key_prefix="upload_smp")

    if st.session_state["active_image"] is not None:
        rgb = st.session_state["active_image"]
        meta = st.session_state["active_image_meta"]
        c_img, c_meta = st.columns([1.2, 1])
        with c_img:
            st.image(rgb, caption=f"Active X-ray: {meta.get('filename', '')}", width="stretch")
        with c_meta:
            st.markdown("### Image Metadata")
            m_df = pd.DataFrame([
                ("Filename", meta.get("filename")),
                ("Format", meta.get("format")),
                ("Resolution", meta.get("resolution")),
                ("Aspect Ratio", meta.get("aspect_ratio")),
                ("File Size", f"{meta.get('file_size_kb')} KB" if meta.get("file_size_kb") is not None else "N/A"),
                ("Original Mode", meta.get("mode")),
                ("Color Channels", meta.get("channels")),
                ("Visually Grayscale", "Yes" if meta.get("visually_grayscale") else "No (contains RGB color)"),
                ("Min / Max Intensity", f"{meta.get('min_intensity')} / {meta.get('max_intensity')}"),
                ("Mean ± Std Intensity", f"{meta.get('mean_intensity')} ± {meta.get('std_intensity')}"),
            ], columns=["Property", "Value"])
            st.dataframe(m_df, width="stretch", hide_index=True)

            if st.button("🗑️ Clear Active Image", width="stretch"):
                for k in ("active_image", "active_image_meta", "active_image_name", "processed_image", "latest_prediction"):
                    st.session_state[k] = None
                st.rerun()

# ---------------------------------------------------------------------------
# 4. Image Preprocessing
# ---------------------------------------------------------------------------
elif page == "Image Preprocessing":
    section_title(
        "Image Preprocessing Pipeline",
        "Color conversion, resizing with optional letterboxing, pixel normalization, and noise removal with quality metrics.",
    )
    rgb, meta = ensure_active_image("prep")
    if rgb is not None:
        with st.sidebar:
            st.markdown("### Preprocessing Controls")
            convert_gray = st.checkbox("Convert RGB → Grayscale", value=True)
            output_rgb = st.checkbox("Convert Grayscale → RGB (3-ch)", value=False, disabled=not convert_gray)
            do_resize = st.checkbox("Resize Image", value=True)
            target_w = st.slider("Target Width (px)", 128, 1024, 512, step=32, disabled=not do_resize)
            target_h = st.slider("Target Height (px)", 128, 1024, 512, step=32, disabled=not do_resize)
            keep_aspect = st.checkbox("Keep Aspect Ratio (Letterbox)", value=True, disabled=not do_resize)
            norm_method = st.selectbox("Pixel Normalization", ["minmax", "scale_01", "zscore", "none"])
            denoise_method = st.selectbox("Noise Removal", ["none", "gaussian", "median", "bilateral", "nlm"])
            denoise_strength = st.slider("Noise Filter Strength / Kernel", 3, 15, 5, step=2, disabled=(denoise_method == "none"))

        proc_img, norm_arr, elapsed_ms, info = preprocess_pipeline(
            rgb_image=rgb,
            convert_gray=convert_gray,
            output_rgb=output_rgb,
            target_width=target_w if do_resize else None,
            target_height=target_h if do_resize else None,
            keep_aspect=keep_aspect,
            normalize_method=norm_method,
            denoise_method=denoise_method,
            denoise_strength=denoise_strength,
        )
        qm = compute_image_quality_metrics(rgb, proc_img)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Execution Time", f"{info['processing_time_ms']:.2f} ms")
        m2.metric("Output Shape", "×".join(str(x) for x in info["output_shape"]))
        m3.metric("PSNR (dB)", "∞" if np.isinf(qm["psnr"]) else f"{qm['psnr']:.2f}")
        m4.metric("SSIM", f"{qm['ssim']:.4f}")

        c1, c2 = st.columns(2)
        with c1:
            st.image(rgb, caption=f"Original ({rgb.shape[1]}×{rgb.shape[0]})", width="stretch")
        with c2:
            st.image(proc_img, caption=f"Preprocessed ({proc_img.shape[1]}×{proc_img.shape[0]})", width="stretch", clamp=True)

        st.markdown(f"**Applied Steps:** {' → '.join(info['steps'])}")
        st.caption(
            f"Normalized tensor stats: min={info['norm_min']}, max={info['norm_max']}, "
            f"mean={info['norm_mean']}, std={info['norm_std']} | MSE={qm['mse']}"
            + (" (dimensions aligned for comparison)" if qm["dimensions_aligned"] else "")
        )

        bc1, bc2 = st.columns(2)
        bc1.download_button(
            "📥 Download Preprocessed Image (PNG)",
            data=array_to_png_bytes(proc_img),
            file_name=f"preprocessed_{meta.get('filename', 'xray')}.png",
            mime="image/png",
            width="stretch",
        )
        if bc2.button("💾 Save as Latest Processed Image (for PDF/Exports)", width="stretch"):
            st.session_state["processed_image"] = proc_img
            st.success("Saved as latest processed image.")

# ---------------------------------------------------------------------------
# 5. Image Enhancement
# ---------------------------------------------------------------------------
elif page == "Image Enhancement":
    section_title(
        "Image Enhancement & Quality Metrics",
        "Interactive OpenCV enhancement filters with execution timing plus MSE, PSNR, and SSIM evaluation.",
    )
    rgb, meta = ensure_active_image("enh")
    if rgb is not None:
        method = st.selectbox("Select Enhancement Method", ENHANCEMENT_METHODS)
        params: dict[str, Any] = {}
        pc1, pc2, pc3 = st.columns(3)
        if method == "Brightness & Contrast Adjustment":
            params["brightness"] = pc1.slider("Brightness (β)", -100, 100, 10)
            params["contrast"] = pc2.slider("Contrast (α)", 0.4, 2.5, 1.3, 0.05)
        elif method == "CLAHE (Adaptive Equalization)":
            params["clip_limit"] = pc1.slider("Clip Limit", 0.5, 8.0, 2.5, 0.25)
            params["tile_grid_size"] = pc2.slider("Tile Grid Size", 2, 16, 8, 2)
        elif method == "Gaussian Filtering":
            params["kernel_size"] = pc1.slider("Kernel Size (odd)", 3, 21, 5, 2)
            params["sigma"] = pc2.slider("Sigma (0 = auto)", 0.0, 5.0, 0.0, 0.2)
        elif method == "Median Filtering":
            params["kernel_size"] = pc1.slider("Kernel Size (odd)", 3, 15, 5, 2)
        elif method == "Bilateral Filtering":
            params["diameter"] = pc1.slider("Pixel Diameter", 3, 19, 9, 2)
            params["sigma_color"] = pc2.slider("Sigma Color", 10, 150, 75, 5)
            params["sigma_space"] = pc3.slider("Sigma Space", 10, 150, 75, 5)
        elif method == "Image Sharpening":
            params["strength"] = pc1.slider("Sharpening Strength", 0.2, 3.0, 1.2, 0.1)
            params["sharp_method"] = pc2.selectbox("Algorithm", ["unsharp_mask", "kernel"])
        elif method == "Noise Reduction (Non-Local Means)":
            params["h"] = pc1.slider("Filter Strength (h)", 3.0, 25.0, 10.0, 1.0)
            params["template_window"] = pc2.slider("Template Window", 3, 11, 7, 2)
            params["search_window"] = pc3.slider("Search Window", 11, 31, 21, 2)

        res = run_enhancement(rgb, method, params)
        st.session_state["processed_image"] = res["processed"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Processing Time", f"{res['processing_time_ms']:.2f} ms")
        m2.metric("MSE", f"{res['metrics']['mse']:.2f}")
        psnr_v = res["metrics"]["psnr"]
        m3.metric("PSNR (dB)", "∞" if np.isinf(psnr_v) else f"{psnr_v:.2f}")
        m4.metric("SSIM", f"{res['metrics']['ssim']:.4f}")

        c1, c2 = st.columns(2)
        with c1:
            st.image(res["original"], caption="Original (Grayscale)", width="stretch")
        with c2:
            st.image(res["processed"], caption=f"Enhanced — {method}", width="stretch")

        st.download_button(
            "📥 Download Enhanced Image (PNG)",
            data=array_to_png_bytes(res["processed"]),
            file_name=f"enhanced_{meta.get('filename', 'xray')}.png",
            mime="image/png",
        )

        with st.expander("📖 What do MSE, PSNR, and SSIM mean?"):
            st.markdown(
                "- **MSE (Mean Squared Error):** Average squared pixel difference between original and processed images (`0` = identical).\n"
                "- **PSNR (Peak Signal-to-Noise Ratio, dB):** Log-scale fidelity measure; higher PSNR means closer pixel preservation relative to the original.\n"
                "- **SSIM (Structural Similarity Index, -1 to 1):** Perceptual similarity based on luminance, contrast, and structure. "
                "Note: contrast-enhancing methods like Histogram Equalization intentionally alter intensities (lower PSNR), yet preserve bone structure (moderate/high SSIM)."
            )

        if st.button("⚡ Benchmark All Enhancement Methods"):
            with st.spinner("Running all enhancement techniques..."):
                bench_df = pd.DataFrame(apply_all_enhancements_summary(rgb))
                st.dataframe(bench_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# 6. Histogram Analysis
# ---------------------------------------------------------------------------
elif page == "Histogram Analysis":
    section_title(
        "Histogram Processing & Intensity Analysis",
        "Grayscale/RGB histograms, cumulative distribution function (CDF), and Histogram Equalization vs CLAHE comparison.",
    )
    rgb, meta = ensure_active_image("hist")
    if rgb is not None:
        cc1, cc2 = st.columns(2)
        clip = cc1.slider("CLAHE Clip Limit", 0.5, 8.0, 2.5, 0.25)
        grid = cc2.slider("CLAHE Tile Grid Size", 2, 16, 8, 2)
        res = run_full_histogram_analysis(rgb, clip_limit=clip, tile_grid_size=grid)

        s_o, s_e, s_c = res["stats_original"], res["stats_equalized"], res["stats_clahe"]
        st.markdown("### Before-and-After Visual Comparison")
        fig_cmp = plot_histogram_comparison(res["gray"], res["equalized"], res["clahe"])
        close_fig(fig_cmp)

        col_g, col_r = st.columns(2)
        with col_g:
            close_fig(plot_grayscale_histogram(res["gray"], "Original Grayscale Histogram & CDF"))
        with col_r:
            close_fig(plot_rgb_histogram(rgb, "RGB Channel Histogram"))
            if meta.get("visually_grayscale"):
                st.caption("ℹ️ Note: This X-ray is visually grayscale, so R, G, and B channels overlap closely.")

        st.markdown("### Pixel Intensity Distribution Summary")
        stat_df = pd.DataFrame([
            {"Image": "Original", "Mean": s_o["mean"], "Std": s_o["std"], "Median": s_o["median"], "Range": s_o["dynamic_range"], "Skewness": s_o["skewness"], "Entropy (bits)": s_o["entropy"], "Time (ms)": 0.0},
            {"Image": "Histogram Equalized", "Mean": s_e["mean"], "Std": s_e["std"], "Median": s_e["median"], "Range": s_e["dynamic_range"], "Skewness": s_e["skewness"], "Entropy (bits)": s_e["entropy"], "Time (ms)": res["eq_time_ms"]},
            {"Image": f"CLAHE (clip={clip})", "Mean": s_c["mean"], "Std": s_c["std"], "Median": s_c["median"], "Range": s_c["dynamic_range"], "Skewness": s_c["skewness"], "Entropy (bits)": s_c["entropy"], "Time (ms)": res["clahe_time_ms"]},
        ])
        st.dataframe(stat_df, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="info-card">
            <strong>How Histogram Processing Improves Bone Visibility:</strong><br/>
            Raw radiographs often cluster pixel intensities inside a narrow mid-tone band, hiding subtle cortical cracks or trabecular texture.
            <strong>Global Histogram Equalization</strong> stretches the CDF across the entire 0–255 range, increasing global contrast but sometimes amplifying background noise.
            <strong>CLAHE</strong> equalizes histograms locally inside small tiles while clipping excessive bin peaks, sharply bringing out bone edges,
            callus regions, and fine hairline discontinuities without saturating bright cortical bone.
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# 7. Frequency Domain Analysis
# ---------------------------------------------------------------------------
elif page == "Frequency Domain Analysis":
    section_title(
        "Frequency Domain Analysis (2D DFT) & JPEG Compression",
        "Fourier spectrum inspection, low-pass / high-pass frequency filtering with inverse DFT reconstruction, and JPEG quality comparison.",
    )
    rgb, meta = ensure_active_image("fft")
    if rgb is not None:
        tab_fft, tab_jpg = st.tabs(["🌊 2D Fourier Filtering", "🗜️ JPEG Compression Demo"])

        with tab_fft:
            c1, c2, c3, c4 = st.columns(4)
            f_type = c1.selectbox("Filter Type", ["low_pass", "high_pass"], format_func=lambda x: "Low-Pass (Smooth)" if x == "low_pass" else "High-Pass (Edges/Detail)")
            mask_style = c2.selectbox("Transfer Function", ["gaussian", "butterworth", "ideal"])
            max_r = max(20, min(rgb.shape[0], rgb.shape[1]) // 2)
            cutoff = c3.slider("Cutoff Radius (D₀)", 5, max_r, min(40, max_r // 2))
            order = c4.slider("Butterworth Order", 1, 6, 2, disabled=(mask_style != "butterworth"))

            res = apply_frequency_filter(rgb, filter_type=f_type, cutoff=cutoff, mask_style=mask_style, butterworth_order=order)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("FFT + IFFT Time", f"{res['processing_time_ms']:.2f} ms")
            m2.metric("MSE", f"{res['metrics']['mse']:.2f}")
            m3.metric("PSNR (dB)", "∞" if np.isinf(res["metrics"]["psnr"]) else f"{res['metrics']['psnr']:.2f}")
            m4.metric("SSIM", f"{res['metrics']['ssim']:.4f}")

            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.image(res["original"], caption="Original Grayscale", width="stretch")
            fc2.image(res["magnitude_spectrum"], caption="2D DFT Log-Magnitude Spectrum", width="stretch")
            fc3.image(res["mask_display"], caption=f"{mask_style.title()} Mask (D₀={cutoff})", width="stretch")
            fc4.image(res["reconstructed"], caption="Reconstructed (Inverse DFT)", width="stretch")

            st.caption("Low frequencies near the spectrum center encode global bone illumination and tissue mass; outer high frequencies encode sharp edges, trabeculae, and noise.")
            st.download_button(
                "📥 Download Filtered Reconstruction (PNG)",
                data=array_to_png_bytes(res["reconstructed"]),
                file_name=f"fft_{f_type}_{meta.get('filename', 'xray')}.png",
                mime="image/png",
            )

        with tab_jpg:
            q_levels = st.multiselect(
                "JPEG Quality Levels to Compare",
                options=[95, 85, 75, 60, 50, 35, 25, 15, 10, 5],
                default=[95, 75, 50, 25, 10],
            )
            if q_levels:
                q_sorted = sorted(q_levels, reverse=True)
                comp = demonstrate_jpeg_compression(rgb, quality_levels=q_sorted)
                comp_df = pd.DataFrame(comp["table"])
                st.caption(f"Raw Uncompressed Pixels: **{comp['raw_pixel_kb']:.2f} KB** · Lossless PNG Baseline: **{comp['png_baseline_kb']:.2f} KB**")
                st.dataframe(comp_df, width="stretch", hide_index=True)

                fig_q = go.Figure()
                fig_q.add_trace(go.Scatter(x=comp_df["File Size (KB)"], y=comp_df["PSNR (dB)"], mode="lines+markers+text", text=[f"Q{q}" for q in comp_df["JPEG Quality"]], textposition="top center", line=dict(color="#00D4FF", width=2.5), marker=dict(size=9), name="PSNR (dB)"))
                style_plotly_dark(fig_q, "Rate-Distortion Curve: File Size vs PSNR (dB)", height=340)
                fig_q.update_layout(xaxis_title="JPEG File Size (KB)", yaxis_title="PSNR (dB)")
                st.plotly_chart(fig_q, width="stretch")

                cols = st.columns(min(len(q_sorted), 5))
                for idx, q in enumerate(q_sorted[:5]):
                    cols[idx].image(comp["images"][q], caption=f"Q={q} ({comp_df.iloc[idx]['File Size (KB)']} KB)", width="stretch")
            else:
                st.warning("Select at least one JPEG quality level.")

# ---------------------------------------------------------------------------
# 8. Segmentation and Edge Detection
# ---------------------------------------------------------------------------
elif page == "Segmentation and Edge Detection":
    section_title(
        "Image Segmentation & Edge Detection",
        "Binary, Adaptive, and Otsu thresholding alongside Canny/Sobel edge detectors, contours, and threshold-based bone region extraction.",
    )
    show_disclaimer("Thresholding and edge detection visualize intensity boundaries and gradients; they do NOT alone identify or confirm a medical fracture.")

    rgb, meta = ensure_active_image("seg")
    if rgb is not None:
        p1, p2, p3, p4 = st.columns(4)
        bin_t = p1.slider("Binary Threshold", 0, 255, 127)
        ada_blk = p2.slider("Adaptive Block Size", 3, 51, 15, 2)
        c_low = p3.slider("Canny Low Threshold", 0, 200, 50)
        c_high = p4.slider("Canny High Threshold", 50, 300, 150)

        p5, p6, p7 = st.columns(3)
        ada_c = p5.slider("Adaptive Constant (C)", -15, 15, 4)
        sob_k = p6.selectbox("Sobel Kernel Size", [3, 5, 7], index=0)
        min_area = p7.slider("Min Contour Area (px²)", 20, 2000, 150, 10)

        res = run_all_segmentation(
            rgb,
            binary_thresh=bin_t,
            adaptive_block=ada_blk,
            adaptive_c=ada_c,
            canny_low=c_low,
            canny_high=c_high,
            sobel_ksize=sob_k,
            min_contour_area=min_area,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Otsu Auto Threshold", f"{res['otsu_threshold']}")
        m2.metric("Foreground Coverage", f"{res['foreground_pct']}%")
        m3.metric("Canny Edge Density", f"{res['edge_density_pct']}%")
        m4.metric("Valid Contours", str(res["contour_count"]))

        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        r1c1.image(res["original"], caption="Original Grayscale", width="stretch")
        r1c2.image(res["binary"], caption=f"Binary Threshold (T={bin_t})", width="stretch")
        r1c3.image(res["adaptive"], caption=f"Adaptive Gaussian (blk={ada_blk})", width="stretch")
        r1c4.image(res["otsu"], caption=f"Otsu Threshold (T={res['otsu_threshold']})", width="stretch")

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        r2c1.image(res["canny"], caption=f"Canny Edges ({c_low}/{c_high})", width="stretch")
        r2c2.image(res["sobel_mag"], caption=f"Sobel Gradient Magnitude (k={sob_k})", width="stretch")
        r2c3.image(res["contour_overlay"], caption=f"Contours Overlay (n={res['contour_count']})", width="stretch")
        r2c4.image(res["segmented_region"], caption="Threshold-Based Region Extraction", width="stretch")

        with st.expander("View Sobel X / Y Derivatives & Execution Timings"):
            sx_c, sy_c = st.columns(2)
            sx_c.image(res["sobel_x"], caption="Sobel X (Vertical Edges)", width="stretch")
            sy_c.image(res["sobel_y"], caption="Sobel Y (Horizontal Edges)", width="stretch")
            t_df = pd.DataFrame(list(res["timings_ms"].items()), columns=["Operation", "Time (ms)"])
            st.dataframe(t_df, width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button("📥 Download Canny Edges (PNG)", data=array_to_png_bytes(res["canny"]), file_name="canny_edges.png", mime="image/png", width="stretch")
        d2.download_button("📥 Download Contour Overlay (PNG)", data=array_to_png_bytes(res["contour_overlay"]), file_name="contour_overlay.png", mime="image/png", width="stretch")

# ---------------------------------------------------------------------------
# 9. Morphological Operations
# ---------------------------------------------------------------------------
elif page == "Morphological Operations":
    section_title(
        "Morphological Image Processing",
        "Erosion, Dilation, Opening, and Closing with customizable structuring element size, shape, and iterations.",
    )
    rgb, meta = ensure_active_image("morph")
    if rgb is not None:
        c1, c2, c3, c4 = st.columns(4)
        k_size = c1.slider("Kernel Size (odd)", 1, 21, 5, 2)
        k_shape = c2.selectbox("Structuring Element", ["ellipse", "rectangular", "cross"])
        iters = c3.slider("Iterations", 1, 5, 1)
        bin_mode = c4.checkbox("Apply on Otsu Binary Mask", value=False)

        res = apply_morphology(rgb, kernel_size=k_size, shape=k_shape, iterations=iters, apply_on_binary=bin_mode)
        st.image(res["input"], caption="Input Image (" + ("Otsu Binary Mask" if bin_mode else "Grayscale X-ray") + ")", width=360)

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.image(res["erosion"], caption=f"Erosion ({res['timings_ms']['Erosion']} ms)", width="stretch")
        mc2.image(res["dilation"], caption=f"Dilation ({res['timings_ms']['Dilation']} ms)", width="stretch")
        mc3.image(res["opening"], caption=f"Opening ({res['timings_ms']['Opening']} ms)", width="stretch")
        mc4.image(res["closing"], caption=f"Closing ({res['timings_ms']['Closing']} ms)", width="stretch")

        st.markdown(
            "- **Erosion:** Shrinks bright bone regions and removes small bright specks.\n"
            "- **Dilation:** Expands bright regions and bridges narrow dark gaps.\n"
            "- **Opening (Erosion → Dilation):** Eliminates isolated bright noise while preserving overall bone shape.\n"
            "- **Closing (Dilation → Erosion):** Seals small dark pinholes inside bright cortical masks."
        )

# ---------------------------------------------------------------------------
# 10. Feature Extraction
# ---------------------------------------------------------------------------
elif page == "Feature Extraction":
    section_title(
        "Quantitative Feature Extraction",
        "Extracts intensity statistics, GLCM texture descriptors, Shannon entropy, and contour shape geometry into a downloadable CSV.",
    )
    rgb, meta = ensure_active_image("feat")
    if rgb is not None:
        glcm_d = st.slider("GLCM Pixel Offset Distance", 1, 5, 1)
        feat_dict, feat_df, diag = extract_features(rgb, image_name=meta.get("filename", "xray"), glcm_distance=glcm_d)
        st.session_state["latest_features"] = feat_dict
        st.session_state["latest_features_df"] = feat_df

        c_left, c_right = st.columns([1.3, 1])
        with c_left:
            st.markdown("### Extracted Feature Table")
            st.dataframe(feat_df, width="stretch", hide_index=True)
        with c_right:
            st.image(diag["overlay"], caption="Foreground Contour & Bounding Box Check", width="stretch")
            if diag["shape_valid"]:
                st.success(diag["shape_note"])
            else:
                st.warning(diag["shape_note"])

        csv_bytes = diag["flat_csv_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Extracted Features (CSV)",
            data=csv_bytes,
            file_name=f"features_{Path(meta.get('filename', 'xray')).stem}.csv",
            mime="text/csv",
            type="primary",
        )

# ---------------------------------------------------------------------------
# 11. AI Fracture Classification (Intelligent Prediction Dashboard)
# ---------------------------------------------------------------------------
elif page == "AI Fracture Classification":
    section_title(
        "Intelligent AI Fracture Classification",
        "Classical DIP + Machine Learning prediction dashboard (SVM RBF Kernel & Random Forest) using Intensity, GLCM, LBP, Edge, FFT & HOG descriptors.",
    )
    show_disclaimer()

    avail = list_available_models()
    if not avail:
        st.warning(
            "No trained ML model bundles found in `saved_models/`. "
            "Open **Model Training** to train SVM or Random Forest on your dataset (or run `python models/train_model.py`)."
        )
    rgb, meta = ensure_active_image("cls")
    if rgb is not None and avail:
        c1, c2, c3 = st.columns([2, 1.4, 1])
        chosen_model = c1.selectbox("Select Trained Model", list(avail.keys()))
        apply_clahe_pre = c2.checkbox("Apply extra CLAHE before extraction", value=False, help="Optional extra contrast boost before feature extraction.")
        run_btn = c3.button("🚀 Analyze & Classify", type="primary", width="stretch")

        input_img = rgb
        if apply_clahe_pre:
            clahe_g, _ = apply_clahe(rgb, clip_limit=2.0, tile_grid_size=8)
            input_img = to_rgb(clahe_g)

        if run_btn:
            with st.spinner(f"Extracting DIP features & running {chosen_model}..."):
                try:
                    pred = classify_xray(input_img, chosen_model)
                    pred["used_clahe"] = apply_clahe_pre
                    st.session_state["latest_prediction"] = pred
                    st.session_state["processed_image"] = input_img
                except Exception as exc:
                    st.error(f"Inference error: {exc}")

        pred = st.session_state["latest_prediction"]
        if pred is not None:
            st.markdown(
                f"""
                <div class="pred-card">
                    <div style="font-size:0.78rem;color:{THEME['accent_secondary']};text-transform:uppercase;letter-spacing:0.08em;font-weight:700;">
                        Classical ML Prediction · {pred['model_name']}
                    </div>
                    <div style="font-size:1.85rem;font-weight:800;color:#FFFFFF;margin:6px 0;">
                        {pred['predicted_class']}
                    </div>
                    <div style="color:#CBD5E1;font-size:0.95rem;">
                        Confidence: <strong style="color:#10B981;">{pred['confidence_pct']:.2f}%</strong> &nbsp;·&nbsp;
                        Inference Time: <strong>{pred['inference_time_ms']:.1f} ms</strong> &nbsp;·&nbsp;
                        Features: <strong>{pred.get('n_features', 'N/A')}</strong> &nbsp;·&nbsp;
                        Classes: <strong>{pred['num_classes']}</strong>
                        {f" &nbsp;·&nbsp; Dataset Label: <code>{meta['true_class']}</code>" if meta.get('true_class') else ""}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            v1, v2 = st.columns([1, 1.35])
            with v1:
                st.image(rgb, caption="Original Uploaded X-ray", width="stretch")
                if apply_clahe_pre:
                    st.image(input_img, caption="Extra CLAHE Pre-Enhanced Input", width="stretch")
            with v2:
                prob_df = pd.DataFrame(pred["probabilities"])
                fig_p = px.bar(
                    prob_df.sort_values("percent", ascending=True),
                    x="percent",
                    y="class_display",
                    orientation="h",
                    text="percent",
                    color="percent",
                    color_continuous_scale=["#1E3A6E", "#2E8BFF", "#00D4FF"],
                )
                fig_p.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
                style_plotly_dark(fig_p, "Predicted Class Probability Distribution (%)", height=max(360, 32 * len(prob_df)))
                fig_p.update_layout(xaxis_range=[0, 108], coloraxis_showscale=False, xaxis_title="Probability (%)", yaxis_title="")
                st.plotly_chart(fig_p, width="stretch")

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "📥 Download Prediction Result (JSON)",
                data=dict_to_json_bytes(pred),
                file_name=f"prediction_{Path(meta.get('filename', 'xray')).stem}.json",
                mime="application/json",
                width="stretch",
            )
            pdf_bytes = generate_pdf_report(
                dataset_summary=st.session_state["dataset_summary"],
                model_metrics_map=get_all_loaded_metrics(),
                latest_prediction=pred,
                latest_features=st.session_state["latest_features"],
                latest_image_meta=meta,
                sample_image=rgb,
            )
            dl2.download_button(
                "📄 Download Prediction PDF Report",
                data=pdf_bytes,
                file_name=f"bone_fracture_prediction_{Path(meta.get('filename', 'xray')).stem}.pdf",
                mime="application/pdf",
                width="stretch",
            )

# ---------------------------------------------------------------------------
# 12. Model Training
# ---------------------------------------------------------------------------
elif page == "Model Training":
    section_title(
        "Classical ML Model Training (No Deep Learning)",
        "Extract DIP features (Intensity + GLCM + Entropy + LBP + Edges + 2D FFT + HOG) and train SVM (RBF Kernel) or Random Forest.",
    )
    if DATASET_DIR is None:
        st.warning(
            "Local `Dataset/` directory is not available in this environment (expected on Streamlit Community Cloud). "
            "Train locally on Windows with:\n```powershell\npython models/train_model.py --model both\n```"
        )
    else:
        st.success(f"Connected to local dataset: `{DATASET_DIR}`")
        c1, c2, c3, c4 = st.columns(4)
        m_choice = c1.selectbox(
            "Classical ML Model",
            ["svm_rbf", "random_forest"],
            format_func=lambda k: "SVM (RBF Kernel)" if k == "svm_rbf" else "Random Forest Classifier",
        )
        cv_folds = c2.slider("Cross-Validation Folds", 3, 7, 5)
        include_hog = c3.checkbox("Include HOG Descriptors", value=True, help="Adds oriented-gradient bone shape features.")
        use_cw = c4.checkbox("Use Balanced Class Weights", value=True)

        p1, p2, p3 = st.columns(3)
        clean_dups = p1.checkbox("Clean Conflicting Train MD5s", value=True)
        svm_c = p2.number_input("SVM Regularization (C)", 0.1, 50.0, 3.0, step=0.5, disabled=(m_choice != "svm_rbf"))
        pca_n = p3.slider("SVM PCA Components", 30, 250, 120, 10, disabled=(m_choice != "svm_rbf"))
        rf_trees = 300
        if m_choice == "random_forest":
            rf_trees = st.slider("Random Forest Trees (n_estimators)", 100, 600, 300, 50)

        st.info("Fast CPU execution: Classical DIP feature extraction + training completes in ~20–60 seconds on a laptop CPU (no GPU or neural network needed).")

        if st.button("🏋️ Train & Evaluate on Unseen Test Set", type="primary"):
            from models.train_model import train_and_evaluate

            prog = st.progress(0.0, text="Starting feature extraction...")
            status_box = st.empty()

            def _cb(frac: float, msg: str) -> None:
                prog.progress(min(max(frac, 0.0), 1.0), text=msg)

            try:
                res = train_and_evaluate(
                    model_key=m_choice,
                    include_hog=include_hog,
                    use_class_weights=use_cw,
                    clean_conflicting_train_dups=clean_dups,
                    cv_folds=cv_folds,
                    svm_c=float(svm_c),
                    pca_components=int(pca_n),
                    rf_estimators=int(rf_trees),
                    progress_callback=_cb,
                )
                tm = res["metrics"]["test_metrics"]
                status_box.success(
                    f"✅ Training complete! {cv_folds}-Fold CV Acc: **{res['metrics']['cv_accuracy_mean']*100:.2f}%** | "
                    f"Unseen Test Accuracy: **{tm['accuracy']*100:.2f}%** | "
                    f"Weighted F1: **{tm['f1_weighted']*100:.2f}%** | Time: **{res['metrics']['training_time_sec']}s**"
                )
            except Exception as exc:
                status_box.error(f"Training failed: {exc}")

# ---------------------------------------------------------------------------
# 13. Model Evaluation
# ---------------------------------------------------------------------------
elif page == "Model Evaluation":
    section_title(
        "Model Evaluation & Comparison",
        "Actual unseen test results: accuracy, precision, recall, F1-score, confusion matrix, ROC curves, CV folds, and SVM vs Random Forest comparison.",
    )
    metrics_map = get_all_loaded_metrics()
    if not metrics_map:
        st.warning("No evaluation metrics found yet. Train SVM or Random Forest in **Model Training** to view real results.")
    else:
        cmp_rows = []
        for mname, payload in metrics_map.items():
            tm = payload.get("test_metrics", {})
            dd = payload.get("deduplicated_test_metrics") or {}
            cmp_rows.append({
                "Model": mname,
                "Features": payload.get("n_features"),
                "CV Acc (%)": round(payload.get("cv_accuracy_mean", 0) * 100, 2),
                "Test Acc (%)": round(tm.get("accuracy", 0) * 100, 2),
                "Prec (W %)": round(tm.get("precision_weighted", 0) * 100, 2),
                "Rec (W %)": round(tm.get("recall_weighted", 0) * 100, 2),
                "F1 (W %)": round(tm.get("f1_weighted", 0) * 100, 2),
                "F1 (Macro %)": round(tm.get("f1_macro", 0) * 100, 2),
                "Macro ROC-AUC": tm.get("roc_auc_macro"),
                "Leakage-Free Acc (%)": round(dd["accuracy"] * 100, 2) if dd else None,
                "Train Time (s)": payload.get("training_time_sec"),
            })
        st.markdown("### 🏆 Side-by-Side Model Comparison")
        cmp_df = pd.DataFrame(cmp_rows)
        st.dataframe(cmp_df, width="stretch", hide_index=True)

        if len(cmp_rows) >= 2:
            melt_df = cmp_df.melt(
                id_vars=["Model"],
                value_vars=["CV Acc (%)", "Test Acc (%)", "Prec (W %)", "Rec (W %)", "F1 (W %)", "F1 (Macro %)"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(melt_df, x="Metric", y="Score", color="Model", barmode="group", color_discrete_sequence=["#2E8BFF", "#00D4FF"])
            style_plotly_dark(fig_cmp, "SVM (RBF Kernel) vs Random Forest — Unseen Test Performance (%)", height=360)
            st.plotly_chart(fig_cmp, width="stretch")

        st.divider()
        sel_model = st.selectbox("Inspect Detailed Evaluation For:", list(metrics_map.keys()))
        payload = metrics_map[sel_model]
        tm = payload["test_metrics"]
        dd = payload.get("deduplicated_test_metrics")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Test Accuracy", f"{tm['accuracy']*100:.2f}%")
        k2.metric("Precision (Weighted)", f"{tm['precision_weighted']*100:.2f}%")
        k3.metric("Recall (Weighted)", f"{tm['recall_weighted']*100:.2f}%")
        k4.metric("F1-Score (Weighted)", f"{tm['f1_weighted']*100:.2f}%")
        k5.metric("Macro ROC-AUC", f"{tm['roc_auc_macro']:.3f}" if tm.get("roc_auc_macro") is not None else "N/A")

        if dd:
            st.info(
                f"🔍 **Leakage-Free Subset Check:** Excluding {payload.get('leaked_test_samples', 0)} test images whose exact MD5 hash "
                f"appeared in train gives **N = {dd['num_samples']}** truly unique test images → "
                f"Accuracy: **{dd['accuracy']*100:.2f}%** | Weighted F1: **{dd['f1_weighted']*100:.2f}%** | Macro AUC: **{dd.get('roc_auc_macro')}**."
            )

        cv_sum = get_model_cv_summary(sel_model)
        if cv_sum:
            st.markdown("### 📊 StratifiedGroupKFold Cross-Validation Results (Training Pool)")
            close_fig(plot_cv_scores(cv_sum, model_name=sel_model))

        tab_cm, tab_rep, tab_roc, tab_imp, tab_disc = st.tabs(
            ["Confusion Matrix", "Classification Report", "ROC Curves", "Feature Importance", "Academic Discussion"]
        )
        with tab_cm:
            norm_cm = st.checkbox("Normalize rows (Recall %)", value=False)
            close_fig(plot_confusion_matrix(tm["confusion_matrix"], tm["class_names"], title=f"{sel_model} — Unseen Test Confusion Matrix", normalize=norm_cm))
        with tab_rep:
            rep_df = report_dict_to_dataframe(tm["classification_report"])
            st.dataframe(rep_df, width="stretch", hide_index=True)
            st.download_button(
                "📥 Download Classification Report (CSV)",
                data=rep_df.to_csv(index=False).encode("utf-8"),
                file_name=f"classification_report_{payload['model_key']}.csv",
                mime="text/csv",
            )
        with tab_roc:
            roc_info = tm.get("roc", {})
            if roc_info.get("available"):
                close_fig(plot_roc_curves(roc_info, model_name=sel_model))
            else:
                st.info("ROC curves could not be computed for this evaluation payload.")
        with tab_imp:
            top_feats = payload.get("top_features", [])
            if top_feats:
                close_fig(plot_feature_importance(top_feats, model_name=sel_model))
                st.dataframe(pd.DataFrame(top_feats), width="stretch", hide_index=True)
            else:
                pca_var = payload.get("hyperparameters", {}).get("pca_explained_variance")
                st.info(
                    "SVM with an RBF kernel operates in PCA-projected nonlinear feature space rather than Gini splits. "
                    + (f"Retained PCA explained variance: **{pca_var*100:.2f}%**." if pca_var else "")
                    + " Select **Random Forest Classifier** to inspect top DIP feature importances."
                )
        with tab_disc:
            st.markdown(
                """
                - **Why Classical DIP + ML?** Pure digital image processing descriptors (GLCM texture, LBP patterns, Canny/Sobel gradients, 2D FFT spectral energy, and HOG orientation histograms) paired with SVM / Random Forest directly align with **DSC4019 – Digital Image Processing**, are transparent and interpretable, train in seconds on CPU, and avoid deep-learning compute/cloud bloat.
                - **Class Imbalance:** The dataset exhibits a **2.11× imbalance** (`Intra-articular`: 104 vs `Comminuted`: 219). Balanced class weights and reporting **weighted & macro F1** prevent majority-class bias.
                - **Label Noise & Duplicate Leakage:** Our MD5 audit uncovered **127 conflicting-label duplicate groups** and **27 cross-split train/test overlaps** in this multi-source dataset. This caps achievable multiclass accuracy honestly and reinforces why reporting leakage-free metrics is essential.
                - **Dataset Scope Limitation:** Because no `Normal` (healthy) bone class exists, the classifier distinguishes fracture sub-types assuming a fractured radiograph input, and cannot confirm whether a bone is healthy vs fractured.
                """
            )

# ---------------------------------------------------------------------------
# 14. Results and Reports
# ---------------------------------------------------------------------------
elif page == "Results and Reports":
    section_title(
        "Results & Report Downloads",
        "Export processed X-rays, feature tables, dataset summaries, evaluation metrics, classification reports, and the full PDF project report.",
    )
    metrics_map = get_all_loaded_metrics()
    summary = st.session_state["dataset_summary"]
    pred = st.session_state["latest_prediction"]
    feats = st.session_state["latest_features"]
    proc_img = st.session_state["processed_image"]
    orig_img = st.session_state["active_image"]

    st.markdown("### 📑 Complete Academic PDF Project Report")
    pdf_bytes = generate_pdf_report(
        dataset_summary=summary,
        model_metrics_map=metrics_map,
        latest_prediction=pred,
        latest_features=feats,
        latest_image_meta=st.session_state["active_image_meta"],
        sample_image=orig_img,
    )
    st.download_button(
        "📥 Generate & Download PDF Project Report",
        data=pdf_bytes,
        file_name="DSC4019_Bone_Fracture_AI_Report.pdf",
        mime="application/pdf",
        type="primary",
    )

    st.divider()
    st.markdown("### 📦 Individual Artifact Downloads")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown("**Processed X-ray Image**")
        if proc_img is not None:
            st.download_button("Download PNG", data=array_to_png_bytes(proc_img), file_name="processed_xray.png", mime="image/png", width="stretch")
        else:
            st.caption("Process an image first.")
    with d2:
        st.markdown("**Extracted Features (CSV)**")
        if feats is not None:
            csv_b = pd.DataFrame([feats]).to_csv(index=False).encode("utf-8")
            st.download_button("Download Features CSV", data=csv_b, file_name="extracted_features.csv", mime="text/csv", width="stretch")
        else:
            st.caption("Run Feature Extraction first.")
    with d3:
        st.markdown("**Dataset Summary (JSON)**")
        if summary is not None:
            st.download_button("Download Dataset JSON", data=dict_to_json_bytes(summary), file_name="dataset_summary.json", mime="application/json", width="stretch")
        else:
            st.caption("Scan dataset first.")

    d4, d5 = st.columns(2)
    with d4:
        st.markdown("**Model Evaluation Metrics (JSON)**")
        if metrics_map:
            st.download_button("Download Evaluation JSON", data=dict_to_json_bytes(metrics_map), file_name="model_evaluation_results.json", mime="application/json", width="stretch")
        else:
            st.caption("No trained model metrics available.")
    with d5:
        st.markdown("**Classification Reports (CSV)**")
        if metrics_map:
            for mname, mdata in metrics_map.items():
                rdf = report_dict_to_dataframe(mdata["test_metrics"]["classification_report"])
                st.download_button(
                    f"Download {mname} Report CSV",
                    data=rdf.to_csv(index=False).encode("utf-8"),
                    file_name=f"report_{mdata['model_key']}.csv",
                    mime="text/csv",
                    width="stretch",
                )
        else:
            st.caption("No classification reports available.")

# ---------------------------------------------------------------------------
# 15. About the Project
# ---------------------------------------------------------------------------
elif page == "About the Project":
    section_title("About the Project", f"{APP_TITLE} — {COURSE_CODE}")
    st.markdown(
        """
        <div class="info-card">
        <h4>Abstract</h4>
        <p>
        This M.Tech Data Science mini-project combines classical Digital Image Processing (DIP) methods with Classical
        Machine Learning classifiers (no deep learning required) to inspect, enhance, analyze, and classify bone fracture
        X-ray radiographs. Users can interactively apply spatial filtering, CLAHE, histogram processing, 2D Fourier domain
        filtering, JPEG compression analysis, edge detection, segmentation, morphology, GLCM/LBP/HOG/FFT feature extraction,
        and fast CPU-friendly SVM &amp; Random Forest classification through a unified Streamlit medical AI dashboard.
        </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    a1, a2 = st.columns(2)
    with a1:
        st.markdown(
            """
            #### Problem Statement & Objectives
            - Raw X-ray images vary widely in resolution, noise, exposure, and contrast, complicating visual interpretation.
            - Build a modular, reproducible DIP workbench covering spatial, intensity, frequency, edge, and morphological operations.
            - Audit dataset integrity (formats, corruption, class imbalance, duplicates, and cross-split leakage).
            - Train and honestly compare **SVM (RBF Kernel)** vs **Random Forest Classifier** on unseen test data using classical DIP features (no deep learning).
            - Provide downloadable PDF/CSV/JSON reports and cloud-ready deployment via Streamlit Community Cloud.
            """
        )
    with a2:
        st.markdown(
            """
            #### Technology Stack
            - **UI & Visualization:** Streamlit, Plotly, Matplotlib, Custom Dark Navy CSS
            - **Image Processing:** OpenCV (headless), Pillow, Scikit-image, SciPy, NumPy
            - **Classical Machine Learning:** Scikit-learn (`SVC` RBF Kernel + PCA, `RandomForestClassifier`), Joblib (zero deep learning)
            - **Analytics & Reports:** Pandas, Scikit-learn, FPDF2
            - **Deployment:** GitHub + Streamlit Community Cloud (`share.streamlit.io`)
            """
        )
    show_disclaimer()
