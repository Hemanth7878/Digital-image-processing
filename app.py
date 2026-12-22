"""OrthoView DIP — Clinical-Grade Bone Fracture Analysis Workstation.

Course: DSC4019 - Digital Image Processing
Classical Digital Image Processing + Classical Machine Learning (SVM & Random Forest).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_TITLE,
    COURSE_CODE,
    DATASET_DIR,
    DEFAULT_MODEL_SPECS,
    MEDICAL_DISCLAIMER,
    NAV_SECTIONS,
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
from modules.evaluation import report_dict_to_dataframe
from modules.feature_extraction import extract_features
from modules.frequency_analysis import (
    apply_frequency_filter,
    demonstrate_jpeg_compression,
)
from modules.histogram import run_full_histogram_analysis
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
from modules.ui_components import (
    LUT_OPTIONS,
    PALETTE,
    apply_colormap_lut,
    clinical_notice,
    inject_workstation_css,
    page_header,
    plot_difference_heatmap,
    plot_fft_3d_surface,
    plot_intensity_line_profile,
    plot_interactive_confusion_matrix,
    plot_interactive_cv,
    plot_interactive_histogram,
    plot_interactive_importance,
    plot_interactive_roc,
    plot_kernel_preview,
    render_before_after_slider,
    render_sidebar_brand,
    render_topbar,
    stat_card,
    style_plotly,
)

# ---------------------------------------------------------------------------
# Page setup & theme injection
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OrthoView DIP — Bone Fracture Workstation",
    page_icon="O",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_workstation_css()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
_STATE_DEFAULTS = {
    "active_image": None,
    "active_image_meta": None,
    "active_image_name": None,
    "processed_image": None,
    "latest_features": None,
    "latest_features_df": None,
    "latest_prediction": None,
    "dual_predictions": None,
    "dataset_summary": None,
}
for _k, _v in _STATE_DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

if st.session_state["dataset_summary"] is None:
    st.session_state["dataset_summary"] = load_cached_summary()

# ---------------------------------------------------------------------------
# Display label mapping (keeps NAV_SECTIONS keys stable for tests/config)
# ---------------------------------------------------------------------------
NAV_DISPLAY = {
    "Home Dashboard": "01   Overview",
    "Dataset Overview": "02   Dataset Audit",
    "Upload X-ray Image": "03   Acquire Study",
    "Image Preprocessing": "04   Preprocessing",
    "Image Enhancement": "05   Enhancement Lab",
    "Histogram Analysis": "06   Histogram & Profile",
    "Frequency Domain Analysis": "07   2D FFT & JPEG",
    "Segmentation and Edge Detection": "08   Segmentation",
    "Morphological Operations": "09   Morphology",
    "Feature Extraction": "10   Feature Vectors",
    "AI Fracture Classification": "11   Diagnostic Predict",
    "Model Training": "12   Model Training",
    "Model Evaluation": "13   Evaluation Suite",
    "Results and Reports": "14   Exports & PDF",
    "About the Project": "15   System Spec",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_sample_selector(key_prefix: str = "sample") -> None:
    samples = sample_images_by_class(DATASET_DIR, split="test", max_per_class=1)
    if not samples:
        samples = sample_images_by_class(DATASET_DIR, split="train", max_per_class=1)
    if not samples:
        return
    options = [f"{s['class_name']}  |  {s['filename']}" for s in samples]
    with st.expander("Load sample radiograph from local dataset"):
        c1, c2 = st.columns([3.5, 1])
        chosen = c1.selectbox("Study sample", options, key=f"{key_prefix}_sel", label_visibility="collapsed")
        if c2.button("Load Study", key=f"{key_prefix}_btn", type="secondary", width="stretch"):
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
                st.session_state["dual_predictions"] = None
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to load sample: {exc}")


def ensure_active_image(page_key: str) -> tuple[np.ndarray, dict[str, Any]] | tuple[None, None]:
    if st.session_state["active_image"] is not None:
        return st.session_state["active_image"], st.session_state["active_image_meta"] or {}

    with st.container(border=True):
        st.markdown("**No active radiograph loaded.** Upload a bone X-ray (`JPG`, `JPEG`, `PNG`, `BMP`) to initialize this module.")
        up = st.file_uploader(
            "Upload radiograph",
            type=UPLOAD_IMAGE_EXTENSIONS,
            key=f"{page_key}_quick_up",
            label_visibility="collapsed",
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


# ---------------------------------------------------------------------------
# Sidebar Command Rail
# ---------------------------------------------------------------------------
ds_exists = DATASET_DIR is not None and DATASET_DIR.exists()
avail_models = list_available_models()

with st.sidebar:
    render_sidebar_brand()
    st.markdown('<div class="pacs-nav-label">Workstation Modules</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        NAV_SECTIONS,
        format_func=lambda s: NAV_DISPLAY.get(s, s),
        label_visibility="collapsed",
        key="nav_radio",
    )

    active_name = st.session_state["active_image_name"]
    st.markdown(
        f"""
        <div class="sidebar-status-box">
            DATASET &nbsp;<b>{'LOCAL CONNECTED' if ds_exists else 'CLOUD STANDBY'}</b><br/>
            MODELS &nbsp;&nbsp;<b>{len(avail_models)} / {len(DEFAULT_MODEL_SPECS)} TRAINED</b><br/>
            ENGINE &nbsp;&nbsp;<b>CLASSICAL DIP + ML</b><br/>
            STUDY &nbsp;&nbsp;&nbsp;<b>{(active_name[:16] + '..') if active_name and len(active_name) > 18 else (active_name or 'NONE')}</b>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Persistent slim PACS telemetry bar at top of every view
render_topbar(
    active_meta=st.session_state["active_image_meta"],
    ds_connected=ds_exists,
    models_ready=len(avail_models),
    models_total=len(DEFAULT_MODEL_SPECS),
)

# ===========================================================================
# 01 / OVERVIEW
# ===========================================================================
if page == "Home Dashboard":
    st.markdown(
        f"""
        <div class="ov-hero">
            <div class="pacs-eyebrow">{COURSE_CODE} · M.TECH DATA SCIENCE</div>
            <div class="ov-title">{APP_TITLE}</div>
            <p class="ov-desc">
                A clinical-style Digital Image Processing workstation combining interactive spatial, intensity,
                frequency-domain, and morphological analysis with interpretable classical machine learning
                (SVM with RBF kernel and balanced Random Forest) — engineered without deep learning dependencies.
            </p>
            <div class="ov-meta-row">
                <span class="ov-tag">1,615 DIP DESCRIPTORS</span>
                <span class="ov-tag">OPENCV · SCIKIT-IMAGE · SCIKIT-LEARN</span>
                <span class="ov-tag">DUAL-MODEL CONSENSUS</span>
                <span class="ov-tag">LEAKAGE-AWARE EVALUATION</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    summary = st.session_state["dataset_summary"]
    reg_rows = get_model_registry_status()
    trained_n = sum(1 for r in reg_rows if r["Trained"])
    best_row = max((r for r in reg_rows if r["Test Accuracy (%)"] is not None), key=lambda r: r["Test Accuracy (%)"], default=None)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        stat_card(
            "Dataset Corpus",
            f"{summary['total_images']:,}" if summary else "STAND-BY",
            f"Splits: <strong>{', '.join(summary['splits_found'])}</strong>" if summary else "Cloud inference ready",
        )
    with k2:
        stat_card(
            "Fracture Classes",
            str(summary["num_classes"]) if summary else "12",
            f"Imbalance: <strong>{summary['imbalance_ratio']}×</strong>" if summary else "Multiclass schema",
        )
    with k3:
        stat_card(
            "Best Test Accuracy",
            f"{best_row['Test Accuracy (%)']:.2f}%" if best_row else "—",
            f"<strong>{best_row['Model']}</strong> (chance: 8.33%)" if best_row else "Train models to populate",
        )
    with k4:
        stat_card(
            "Active Classifiers",
            f"{trained_n} / {len(DEFAULT_MODEL_SPECS)}",
            "SVM-RBF · Random Forest" if trained_n else "Pending training",
        )

    st.markdown(
        """
        <div class="pipe-grid">
            <div class="pipe-node"><div class="pipe-num">STAGE 01</div><div class="pipe-name">Ingest & Validate</div><div class="pipe-detail">EXIF, mode normalization, size & byte integrity checks</div></div>
            <div class="pipe-node"><div class="pipe-num">STAGE 02</div><div class="pipe-name">Spatial / Hist</div><div class="pipe-detail">CLAHE, denoising, sharpening, scanline profiles</div></div>
            <div class="pipe-node"><div class="pipe-num">STAGE 03</div><div class="pipe-name">2D Frequency</div><div class="pipe-detail">DFT 3D spectrum, LP/HP filters, JPEG rate-distortion</div></div>
            <div class="pipe-node"><div class="pipe-num">STAGE 04</div><div class="pipe-name">Edge & Morph</div><div class="pipe-detail">Otsu, Canny, Sobel, contours & structuring elements</div></div>
            <div class="pipe-node"><div class="pipe-num">STAGE 05</div><div class="pipe-name">Feature Vector</div><div class="pipe-detail">GLCM, LBP, entropy, FFT energy, Sobel & HOG</div></div>
            <div class="pipe-node"><div class="pipe-num">STAGE 06</div><div class="pipe-name">ML Inference</div><div class="pipe-detail">SVM-RBF vs Random Forest probability & consensus</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns([1.25, 1])
    with c_left:
        st.markdown("##### Model Registry Benchmark")
        reg_df = pd.DataFrame(reg_rows)[["Model", "Trained", "Input Size", "Model Size (MB)", "CV Acc (%)", "Test Accuracy (%)", "Weighted F1 (%)"]]
        st.dataframe(reg_df, width="stretch", hide_index=True)

        if summary:
            dist_df = pd.DataFrame(summary["class_distribution"])
            fig_ov = go.Figure()
            fig_ov.add_trace(go.Bar(x=dist_df["Class"], y=dist_df["Train"], name="Train", marker_color="#38BDF8"))
            fig_ov.add_trace(go.Bar(x=dist_df["Class"], y=dist_df["Test"], name="Test", marker_color="#1E40AF"))
            style_plotly(fig_ov, "Dataset Class Balance Across Pre-Split Folders", height=290)
            fig_ov.update_layout(barmode="stack", xaxis_tickangle=-35, margin=dict(l=40, r=16, t=40, b=90))
            st.plotly_chart(fig_ov, width="stretch")

    with c_right:
        st.markdown("##### Quick Start — Acquire Study")
        with st.container(border=True):
            up_home = st.file_uploader("Drop a radiograph (JPG, JPEG, PNG, BMP)", type=UPLOAD_IMAGE_EXTENSIONS, key="home_up")
            if up_home is not None:
                raw = up_home.getvalue()
                ok, msg, meta = validate_uploaded_image(raw, up_home.name, UPLOAD_IMAGE_EXTENSIONS)
                if not ok:
                    st.error(msg)
                else:
                    rgb = pil_to_rgb_array(load_image_universal(raw))
                    st.session_state["active_image"] = rgb
                    st.session_state["active_image_meta"] = meta
                    st.session_state["active_image_name"] = up_home.name
                    st.session_state["processed_image"] = rgb
                    st.session_state["latest_prediction"] = None
                    st.session_state["dual_predictions"] = None
                    st.success(f"Loaded `{up_home.name}` ({meta['resolution']}).")
            load_sample_selector(key_prefix="home_smp")

        if st.session_state["active_image"] is not None:
            st.image(st.session_state["active_image"], caption=f"Active: {st.session_state['active_image_name']}", width="stretch")

    clinical_notice(MEDICAL_DISCLAIMER, "Research Prototype")

# ===========================================================================
# 02 / DATASET AUDIT
# ===========================================================================
elif page == "Dataset Overview":
    page_header(
        "MODULE 02 / CORPUS TELEMETRY",
        "Dataset Overview & Integrity Audit",
        "Automated directory layout discovery, format/mode verification, MD5 duplicate detection, and train-test leakage analysis.",
    )

    col_btn, col_meta = st.columns([1, 3.5])
    if col_btn.button("Rescan Local Dataset", type="primary", width="stretch"):
        if DATASET_DIR is None:
            st.warning("Local `Dataset/` directory not found. Place it beside the project or set `BONE_FRACTURE_DATASET_DIR`.")
        else:
            with st.spinner("Scanning images and hashing MD5 signatures..."):
                res = scan_dataset(DATASET_DIR, save_summary=True)
                if "summary" in res:
                    st.session_state["dataset_summary"] = res["summary"]
                    st.rerun()
                else:
                    st.error(res.get("error", "Scan failed."))

    summary = st.session_state["dataset_summary"]
    if not summary:
        st.info("No cached dataset audit available in this cloud session. All DIP & ML inference modules remain active via upload.")
    else:
        col_meta.caption(f"Root: `{summary.get('root', 'cached')}`  ·  Layout: `{summary.get('structure_mode')}`  ·  Splits: `{', '.join(summary['splits_found'])}`")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            stat_card("Total Radiographs", f"{summary['total_images']:,}", f"Train {summary['split_totals'].get('train', 0)} · Test {summary['split_totals'].get('test', 0)}")
        with c2:
            stat_card("Categories", str(summary["num_classes"]), f"Max/Min ratio: <strong>{summary['imbalance_ratio']}×</strong>")
        with c3:
            stat_card("Corrupted / 0-Byte", f"{summary['corrupted_count']} / {summary['zero_byte_count']}", f"Animated GIFs: {summary.get('animated_gif_count', 0)}")
        with c4:
            stat_card("MD5 Dup Groups", str(summary["dup_groups_count"]), f"Cross-split: <strong>{summary['cross_split_dup_groups']}</strong> · Conflict: <strong>{summary['cross_class_dup_groups']}</strong>")

        if not summary.get("has_normal_class", True):
            clinical_notice(
                "No `Normal` / healthy bone folder exists in this dataset. Classification operates strictly across the 12 fracture sub-types.",
                "Dataset Scope",
            )

        dist_df = pd.DataFrame(summary["class_distribution"])
        t_dist, t_fmt, t_leak, t_gal = st.tabs(["Class Distribution", "Formats & Modes", "Duplicate & Leakage Audit", "Specimen Gallery"])

        with t_dist:
            fig = px.bar(
                dist_df,
                x="Class",
                y=[c for c in ["Train", "Val", "Test", "All (Unsplit)"] if dist_df[c].sum() > 0],
                barmode="stack",
                color_discrete_sequence=["#38BDF8", "#10B981", "#1E40AF", "#F59E0B"],
            )
            style_plotly(fig, "Sample Count per Fracture Sub-Type", height=420)
            fig.update_layout(xaxis_tickangle=-35, legend_title_text="Split")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(dist_df, width="stretch", hide_index=True)

        with t_fmt:
            cf1, cf2 = st.columns(2)
            ext_df = pd.DataFrame(list(summary["extensions"].items()), columns=["Format", "Count"]).sort_values("Count", ascending=False)
            mode_df = pd.DataFrame(list(summary["color_modes"].items()), columns=["Mode", "Count"]).sort_values("Count", ascending=False)
            with cf1:
                fe = go.Figure(data=[go.Pie(labels=ext_df["Format"], values=ext_df["Count"], hole=0.58, marker=dict(colors=["#38BDF8", "#0284C7", "#1E40AF", "#10B981", "#F59E0B"]))])
                style_plotly(fe, "File Extensions", height=320)
                st.plotly_chart(fe, width="stretch")
            with cf2:
                fm = go.Figure(data=[go.Bar(x=mode_df["Mode"], y=mode_df["Count"], marker_color=["#38BDF8", "#10B981", "#F59E0B", "#818CF8"][:len(mode_df)])])
                style_plotly(fm, "Color Modes Detected", height=320)
                st.plotly_chart(fm, width="stretch")
            ws, hs = summary["width_stats"], summary["height_stats"]
            st.caption(f"Width range: {ws['min']}–{ws['max']} px (median {ws['median']} px)  |  Height range: {hs['min']}–{hs['max']} px (median {hs['median']} px)")

        with t_leak:
            st.markdown(f"**Patient Identifier Check:** {summary['patient_id_note']}")
            if summary["cross_split_dup_groups"] > 0 or summary["cross_class_dup_groups"] > 0:
                clinical_notice(
                    f"Detected {summary['dup_groups_count']} exact MD5 duplicate groups ({summary['extra_dup_files']} redundant files): "
                    f"{summary['cross_split_dup_groups']} cross-split train/test overlaps ({summary.get('leaked_test_file_count', 0)} test files) "
                    f"and {summary['cross_class_dup_groups']} cross-class conflicting-label groups. Training uses StratifiedGroupKFold on hashes "
                    f"and evaluation reports both full-test and leakage-free metrics.",
                    "Integrity Warning",
                )
            if summary.get("cross_split_examples"):
                st.markdown("**Sample Cross-Split Overlaps (Train / Test)**")
                st.dataframe(pd.DataFrame(summary["cross_split_examples"]), width="stretch", hide_index=True)
            if summary.get("cross_class_examples"):
                st.markdown("**Sample Conflicting-Label Duplicates**")
                st.dataframe(pd.DataFrame(summary["cross_class_examples"]), width="stretch", hide_index=True)

        with t_gal:
            samples = sample_images_by_class(DATASET_DIR, split="train", max_per_class=1)
            if not samples:
                st.info("Local dataset images are not attached in this deployment environment.")
            else:
                cols = st.columns(4)
                for i, s in enumerate(samples):
                    with cols[i % 4]:
                        try:
                            im = pil_to_rgb_array(load_image_universal(s["path"]))
                            st.image(im, caption=s["class_name"], width="stretch")
                        except Exception:
                            st.caption(f"{s['class_name']} (unreadable)")

        st.download_button(
            "Download Audit JSON",
            data=dict_to_json_bytes(summary),
            file_name="dataset_summary.json",
            mime="application/json",
        )

# ===========================================================================
# 03 / ACQUIRE STUDY
# ===========================================================================
elif page == "Upload X-ray Image":
    page_header(
        "MODULE 03 / IMAGE ACQUISITION",
        "Acquire Bone Radiograph",
        "Upload and validate JPG, JPEG, PNG, or BMP radiographs. The loaded study propagates automatically across all DIP and diagnostic modules.",
    )

    with st.container(border=True):
        uploaded = st.file_uploader(
            "Select bone X-ray file (max 25 MB)",
            type=UPLOAD_IMAGE_EXTENSIONS,
            help="Supported formats: JPG, JPEG, PNG, BMP.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            ok, msg, meta = validate_uploaded_image(raw_bytes, uploaded.name, allowed_extensions=UPLOAD_IMAGE_EXTENSIONS)
            if not ok:
                st.error(msg)
            else:
                rgb = pil_to_rgb_array(load_image_universal(raw_bytes))
                st.session_state["active_image"] = rgb
                st.session_state["active_image_meta"] = meta
                st.session_state["active_image_name"] = uploaded.name
                st.session_state["processed_image"] = rgb
                st.session_state["latest_prediction"] = None
                st.session_state["dual_predictions"] = None
                st.success(f"Study validated: {uploaded.name} ({meta['resolution']}).")

    load_sample_selector(key_prefix="upload_smp")

    if st.session_state["active_image"] is not None:
        rgb = st.session_state["active_image"]
        meta = st.session_state["active_image_meta"]
        c_img, c_meta = st.columns([1.25, 1])
        with c_img:
            lut = st.selectbox("Display LUT", LUT_OPTIONS, key="acq_lut")
            st.image(apply_colormap_lut(rgb, lut), caption=f"{meta.get('filename', '')}  ·  {lut}", width="stretch")
        with c_meta:
            st.markdown("##### Study Metadata")
            m_df = pd.DataFrame([
                ("Filename", str(meta.get("filename"))),
                ("Format", str(meta.get("format"))),
                ("Resolution", str(meta.get("resolution"))),
                ("Aspect Ratio", str(meta.get("aspect_ratio"))),
                ("File Size", f"{meta.get('file_size_kb')} KB" if meta.get("file_size_kb") is not None else "N/A"),
                ("Original Mode", str(meta.get("mode"))),
                ("Channels", str(meta.get("channels"))),
                ("Visually Grayscale", "Yes" if meta.get("visually_grayscale") else "No"),
                ("Dynamic Range", f"{meta.get('min_intensity')} – {meta.get('max_intensity')}"),
                ("Mean / Std", f"{meta.get('mean_intensity')} / {meta.get('std_intensity')}"),
            ], columns=["Attribute", "Value"])
            st.dataframe(m_df, width="stretch", hide_index=True)

            if st.button("Clear Active Study", width="stretch"):
                for k in ("active_image", "active_image_meta", "active_image_name", "processed_image", "latest_prediction", "dual_predictions"):
                    st.session_state[k] = None
                st.rerun()

# ===========================================================================
# 04 / PREPROCESSING
# ===========================================================================
elif page == "Image Preprocessing":
    page_header(
        "MODULE 04 / PIPELINE CONDITIONING",
        "Image Preprocessing",
        "Color-space normalization, aspect-preserving resizing, intensity scaling, and spatial denoising with interactive curtain comparison.",
    )
    rgb, meta = ensure_active_image("prep")
    if rgb is not None:
        c_ctrl, c_view = st.columns([1, 2.3])
        with c_ctrl:
            with st.container(border=True):
                st.markdown("##### Parameters")
                convert_gray = st.checkbox("RGB to Grayscale", value=True)
                output_rgb = st.checkbox("Expand back to 3-ch RGB", value=False, disabled=not convert_gray)
                do_resize = st.checkbox("Resize target", value=True)
                target_w = st.slider("Width (px)", 128, 1024, 512, step=32, disabled=not do_resize)
                target_h = st.slider("Height (px)", 128, 1024, 512, step=32, disabled=not do_resize)
                keep_aspect = st.checkbox("Preserve aspect (letterbox)", value=True, disabled=not do_resize)
                norm_method = st.selectbox("Normalization", ["minmax", "scale_01", "zscore", "none"])
                denoise_method = st.selectbox("Denoising filter", ["none", "gaussian", "median", "bilateral", "nlm"])
                denoise_strength = st.slider("Filter kernel / strength", 3, 15, 5, step=2, disabled=(denoise_method == "none"))
                lut = st.selectbox("Viewer LUT", LUT_OPTIONS, key="prep_lut")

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

        with c_view:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latency", f"{info['processing_time_ms']:.2f} ms")
            m2.metric("Shape", "×".join(str(x) for x in info["output_shape"]))
            m3.metric("PSNR", "Inf" if np.isinf(qm["psnr"]) else f"{qm['psnr']:.2f} dB")
            m4.metric("SSIM", f"{qm['ssim']:.4f}")

            render_before_after_slider(
                before_img=rgb,
                after_img=apply_colormap_lut(proc_img, lut),
                before_label="ORIGINAL",
                after_label="PREPROCESSED",
                height=440,
                widget_id="prep",
            )
            st.caption(f"Pipeline: {'  ->  '.join(info['steps'])}  |  Tensor range [{info['norm_min']}, {info['norm_max']}]  |  MSE={qm['mse']}")
            bc1, bc2 = st.columns(2)
            bc1.download_button(
                "Export Preprocessed PNG",
                data=array_to_png_bytes(proc_img),
                file_name=f"preprocessed_{meta.get('filename', 'xray')}.png",
                mime="image/png",
                width="stretch",
            )
            if bc2.button("Store for PDF Report", width="stretch"):
                st.session_state["processed_image"] = proc_img
                st.success("Stored as latest processed output.")

# ===========================================================================
# 05 / ENHANCEMENT LAB
# ===========================================================================
elif page == "Image Enhancement":
    page_header(
        "MODULE 05 / SPATIAL & CONTRAST LAB",
        "Image Enhancement & Fidelity Metrics",
        "Interactive OpenCV enhancement filters with draggable split-screen inspection, pixel delta heatmap, and MSE/PSNR/SSIM benchmarking.",
    )
    rgb, meta = ensure_active_image("enh")
    if rgb is not None:
        c_ctrl, c_view = st.columns([1, 2.35])
        with c_ctrl:
            with st.container(border=True):
                method = st.selectbox("Enhancement Method", ENHANCEMENT_METHODS)
                params: dict[str, Any] = {}
                if method == "Brightness & Contrast Adjustment":
                    params["brightness"] = st.slider("Brightness (beta)", -100, 100, 10)
                    params["contrast"] = st.slider("Contrast (alpha)", 0.4, 2.5, 1.3, 0.05)
                elif method == "CLAHE (Adaptive Equalization)":
                    params["clip_limit"] = st.slider("Clip Limit", 0.5, 8.0, 2.5, 0.25)
                    params["tile_grid_size"] = st.slider("Tile Grid", 2, 16, 8, 2)
                elif method == "Gaussian Filtering":
                    params["kernel_size"] = st.slider("Kernel Size", 3, 21, 5, 2)
                    params["sigma"] = st.slider("Sigma (0=auto)", 0.0, 5.0, 0.0, 0.2)
                elif method == "Median Filtering":
                    params["kernel_size"] = st.slider("Kernel Size", 3, 15, 5, 2)
                elif method == "Bilateral Filtering":
                    params["diameter"] = st.slider("Diameter", 3, 19, 9, 2)
                    params["sigma_color"] = st.slider("Sigma Color", 10, 150, 75, 5)
                    params["sigma_space"] = st.slider("Sigma Space", 10, 150, 75, 5)
                elif method == "Image Sharpening":
                    params["strength"] = st.slider("Strength", 0.2, 3.0, 1.2, 0.1)
                    params["sharp_method"] = st.selectbox("Operator", ["unsharp_mask", "kernel"])
                elif method == "Noise Reduction (Non-Local Means)":
                    params["h"] = st.slider("Filter h", 3.0, 25.0, 10.0, 1.0)
                    params["template_window"] = st.slider("Template Window", 3, 11, 7, 2)
                    params["search_window"] = st.slider("Search Window", 11, 31, 21, 2)
                lut = st.selectbox("Display LUT", LUT_OPTIONS, key="enh_lut")
                res = run_enhancement(rgb, method, params)
                st.session_state["processed_image"] = res["processed"]
                st.download_button(
                    "Export Enhanced PNG",
                    data=array_to_png_bytes(res["processed"]),
                    file_name=f"enhanced_{meta.get('filename', 'xray')}.png",
                    mime="image/png",
                    width="stretch",
                )

        with c_view:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Latency", f"{res['processing_time_ms']:.2f} ms")
            m2.metric("MSE", f"{res['metrics']['mse']:.2f}")
            pv = res["metrics"]["psnr"]
            m3.metric("PSNR", "Inf" if np.isinf(pv) else f"{pv:.2f} dB")
            m4.metric("SSIM", f"{res['metrics']['ssim']:.4f}")

            t_slide, t_delta, t_bench = st.tabs(["Split Curtain Compare", "Pixel Delta Heatmap", "All-Filter Benchmark"])
            with t_slide:
                render_before_after_slider(
                    before_img=res["original"],
                    after_img=apply_colormap_lut(res["processed"], lut),
                    before_label="ORIGINAL",
                    after_label=method.upper()[:24],
                    height=440,
                    widget_id="enh",
                )
            with t_delta:
                st.plotly_chart(plot_difference_heatmap(res["original"], res["processed"]), width="stretch")
                st.caption("Highlights exact spatial regions modified by the selected filter (brighter = larger intensity delta).")
            with t_bench:
                if st.button("Run Benchmark Across All 8 Filters", type="primary"):
                    bench_df = pd.DataFrame(apply_all_enhancements_summary(rgb))
                    st.dataframe(bench_df, width="stretch", hide_index=True)
                    fb = go.Figure()
                    fb.add_trace(go.Bar(x=bench_df["Method"], y=bench_df["SSIM"], name="SSIM", marker_color="#38BDF8"))
                    style_plotly(fb, "Structural Similarity (SSIM) by Enhancement Filter", height=320)
                    fb.update_layout(xaxis_tickangle=-25, yaxis_range=[0, 1.05])
                    st.plotly_chart(fb, width="stretch")
                else:
                    st.info("Click above to execute and compare MSE, PSNR, SSIM, and latency across all 8 OpenCV methods.")

# ===========================================================================
# 06 / HISTOGRAM & SCANLINE PROFILE
# ===========================================================================
elif page == "Histogram Analysis":
    page_header(
        "MODULE 06 / INTENSITY & DENSITOMETRY",
        "Histogram Processing & Scanline Profile",
        "Interactive overlaid histograms (Original vs Equalization vs CLAHE), RGB channel distributions, and horizontal cortical intensity profiling.",
    )
    rgb, meta = ensure_active_image("hist")
    if rgb is not None:
        p1, p2, p3 = st.columns(3)
        clip = p1.slider("CLAHE Clip Limit", 0.5, 8.0, 2.5, 0.25)
        grid = p2.slider("CLAHE Tile Grid", 2, 16, 8, 2)
        scan_pct = p3.slider("Scanline Row (% height)", 5, 95, 50, 1)

        res = run_full_histogram_analysis(rgb, clip_limit=clip, tile_grid_size=grid)
        s_o, s_e, s_c = res["stats_original"], res["stats_equalized"], res["stats_clahe"]

        t_ov, t_line, t_rgb = st.tabs(["Histogram Comparison", "Scanline Intensity Profile", "RGB Channels"])
        with t_ov:
            st.plotly_chart(plot_interactive_histogram(res["gray"], res["equalized"], res["clahe"]), width="stretch")
            g1, g2, g3 = st.columns(3)
            g1.image(res["gray"], caption=f"Original  ·  H={s_o['entropy']} bits", width="stretch")
            g2.image(res["equalized"], caption=f"Hist. Equalized  ·  H={s_e['entropy']} bits", width="stretch")
            g3.image(res["clahe"], caption=f"CLAHE (c={clip})  ·  H={s_c['entropy']} bits", width="stretch")
        with t_line:
            prof_fig, annotated = plot_intensity_line_profile(res["clahe"], row_ratio=scan_pct / 100.0, label="CLAHE Scanline")
            lc1, lc2 = st.columns([1, 1.8])
            lc1.image(annotated, caption=f"Scanline Y = {scan_pct}%", width="stretch")
            lc2.plotly_chart(prof_fig, width="stretch")
            st.caption("Sharp drops along a bright cortical ridge on the scanline profile correspond to potential intensity discontinuities.")
        with t_rgb:
            x = np.arange(256)
            fr = go.Figure()
            for idx, (lbl, clr) in enumerate([("Red", "#F43F5E"), ("Green", "#10B981"), ("Blue", "#38BDF8")]):
                import cv2
                hr = cv2.calcHist([rgb], [idx], None, [256], [0, 256]).ravel()
                fr.add_trace(go.Scatter(x=x, y=hr, name=lbl, line=dict(color=clr, width=1.6)))
            style_plotly(fr, "RGB Channel Intensity Histograms", height=340)
            st.plotly_chart(fr, width="stretch")

        stat_df = pd.DataFrame([
            {"Variant": "Original", "Mean": s_o["mean"], "Std": s_o["std"], "Median": s_o["median"], "Range": s_o["dynamic_range"], "Skewness": s_o["skewness"], "Entropy (bits)": s_o["entropy"], "Latency (ms)": 0.0},
            {"Variant": "Hist. Equalized", "Mean": s_e["mean"], "Std": s_e["std"], "Median": s_e["median"], "Range": s_e["dynamic_range"], "Skewness": s_e["skewness"], "Entropy (bits)": s_e["entropy"], "Latency (ms)": res["eq_time_ms"]},
            {"Variant": f"CLAHE (clip={clip})", "Mean": s_c["mean"], "Std": s_c["std"], "Median": s_c["median"], "Range": s_c["dynamic_range"], "Skewness": s_c["skewness"], "Entropy (bits)": s_c["entropy"], "Latency (ms)": res["clahe_time_ms"]},
        ])
        st.dataframe(stat_df, width="stretch", hide_index=True)

# ===========================================================================
# 07 / FREQUENCY DOMAIN (2D DFT & JPEG)
# ===========================================================================
elif page == "Frequency Domain Analysis":
    page_header(
        "MODULE 07 / SPECTRAL TRANSFORM LAB",
        "2D Discrete Fourier Transform & JPEG Rate-Distortion",
        "Interactive rotatable 3D DFT log-magnitude spectrum, spatial frequency filtering (Gaussian / Butterworth / Ideal), inverse reconstruction, and JPEG quality analysis.",
    )
    rgb, meta = ensure_active_image("fft")
    if rgb is not None:
        t_fft, t_3d, t_jpg = st.tabs(["2D Frequency Filtering", "3D DFT Surface Spectrum", "JPEG Compression Analysis"])
        c1, c2, c3, c4 = st.columns(4)
        f_type = c1.selectbox("Passband", ["low_pass", "high_pass"], format_func=lambda x: "Low-Pass (Smooth)" if x == "low_pass" else "High-Pass (Detail/Edges)")
        mask_style = c2.selectbox("Transfer Function", ["gaussian", "butterworth", "ideal"])
        max_r = max(20, min(rgb.shape[0], rgb.shape[1]) // 2)
        cutoff = c3.slider("Cutoff Radius (D0)", 5, max_r, min(40, max_r // 2))
        order = c4.slider("Butterworth Order", 1, 6, 2, disabled=(mask_style != "butterworth"))
        res = apply_frequency_filter(rgb, filter_type=f_type, cutoff=cutoff, mask_style=mask_style, butterworth_order=order)

        with t_fft:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("FFT+IFFT Time", f"{res['processing_time_ms']:.2f} ms")
            m2.metric("MSE", f"{res['metrics']['mse']:.2f}")
            m3.metric("PSNR", "Inf" if np.isinf(res["metrics"]["psnr"]) else f"{res['metrics']['psnr']:.2f} dB")
            m4.metric("SSIM", f"{res['metrics']['ssim']:.4f}")
            fc1, fc2 = st.columns([1.65, 1])
            with fc1:
                render_before_after_slider(res["original"], res["reconstructed"], "ORIGINAL", f"{f_type.upper()} (D0={cutoff})", height=390, widget_id="fft")
            with fc2:
                st.image(res["magnitude_spectrum"], caption="2D DFT Log-Magnitude Spectrum", width="stretch")
                st.image(res["mask_display"], caption=f"{mask_style.title()} Transfer Mask", width="stretch")
            st.download_button("Export Reconstruction PNG", data=array_to_png_bytes(res["reconstructed"]), file_name=f"fft_{f_type}.png", mime="image/png")

        with t_3d:
            st.plotly_chart(plot_fft_3d_surface(res["magnitude_spectrum"]), width="stretch")
            st.caption("Orbit the surface to examine DC peak energy (center) vs high-frequency cortical detail and noise energy (outer perimeter).")

        with t_jpg:
            q_levels = st.multiselect("JPEG Quality Levels", [95, 85, 75, 60, 50, 35, 25, 15, 10, 5], default=[95, 75, 50, 25, 10])
            if q_levels:
                qs = sorted(q_levels, reverse=True)
                comp = demonstrate_jpeg_compression(rgb, quality_levels=qs)
                cdf = pd.DataFrame(comp["table"])
                st.caption(f"Raw Uncompressed: {comp['raw_pixel_kb']:.2f} KB  |  Lossless PNG: {comp['png_baseline_kb']:.2f} KB")
                fq = go.Figure()
                fq.add_trace(go.Scatter(x=cdf["File Size (KB)"], y=cdf["PSNR (dB)"], mode="lines+markers+text", text=[f"Q{q}" for q in cdf["JPEG Quality"]], textposition="top center", line=dict(color="#38BDF8", width=2.2), marker=dict(size=8)))
                style_plotly(fq, "Rate-Distortion Curve (JPEG Size vs PSNR)", height=320)
                fq.update_layout(xaxis_title="JPEG File Size (KB)", yaxis_title="PSNR (dB)")
                st.plotly_chart(fq, width="stretch")
                st.dataframe(cdf, width="stretch", hide_index=True)
                cols = st.columns(min(len(qs), 5))
                for idx, q in enumerate(qs[:5]):
                    cols[idx].image(comp["images"][q], caption=f"Q={q} · {cdf.iloc[idx]['File Size (KB)']} KB", width="stretch")

# ===========================================================================
# 08 / SEGMENTATION & EDGE DETECTION
# ===========================================================================
elif page == "Segmentation and Edge Detection":
    page_header(
        "MODULE 08 / BOUNDARY & REGION ANALYSIS",
        "Segmentation & Edge Detection",
        "Binary, Adaptive, and Otsu thresholding alongside Canny/Sobel edge operators, contour extraction, and threshold-based segmentation.",
    )
    clinical_notice("Thresholding and edge detection isolate intensity gradients and cortical boundaries; they do NOT alone confirm a medical fracture.", "Scope Constraint")
    rgb, meta = ensure_active_image("seg")
    if rgb is not None:
        p1, p2, p3, p4 = st.columns(4)
        bin_t = p1.slider("Binary T", 0, 255, 127)
        ada_blk = p2.slider("Adaptive Block", 3, 51, 15, 2)
        c_low = p3.slider("Canny Low", 0, 200, 50)
        c_high = p4.slider("Canny High", 50, 300, 150)

        p5, p6, p7 = st.columns(3)
        ada_c = p5.slider("Adaptive C", -15, 15, 4)
        sob_k = p6.selectbox("Sobel Kernel", [3, 5, 7], index=0)
        min_area = p7.slider("Min Contour Area (px²)", 20, 2000, 150, 10)

        res = run_all_segmentation(rgb, bin_t, ada_blk, ada_c, c_low, c_high, sob_k, min_area)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Otsu Auto-T", f"{res['otsu_threshold']}")
        m2.metric("Foreground", f"{res['foreground_pct']}%")
        m3.metric("Edge Density", f"{res['edge_density_pct']}%")
        m4.metric("Valid Contours", str(res["contour_count"]))

        t_quad, t_curtain, t_sobel = st.tabs(["PACS Multi-View", "Overlay Split Compare", "Sobel Derivatives & Timing"])
        with t_quad:
            r1 = st.columns(4)
            r1[0].image(res["original"], caption="01 · Original", width="stretch")
            r1[1].image(res["binary"], caption=f"02 · Binary (T={bin_t})", width="stretch")
            r1[2].image(res["adaptive"], caption=f"03 · Adaptive (b={ada_blk})", width="stretch")
            r1[3].image(res["otsu"], caption=f"04 · Otsu (T={res['otsu_threshold']})", width="stretch")
            r2 = st.columns(4)
            r2[0].image(res["canny"], caption=f"05 · Canny ({c_low}/{c_high})", width="stretch")
            r2[1].image(res["sobel_mag"], caption=f"06 · Sobel Mag (k={sob_k})", width="stretch")
            r2[2].image(res["contour_overlay"], caption=f"07 · Contours (n={res['contour_count']})", width="stretch")
            r2[3].image(res["segmented_region"], caption="08 · Segmented Region", width="stretch")
        with t_curtain:
            render_before_after_slider(res["original"], res["contour_overlay"], "ORIGINAL", "CONTOUR OVERLAY", height=440, widget_id="seg")
        with t_sobel:
            sc1, sc2 = st.columns(2)
            sc1.image(res["sobel_x"], caption="Sobel X (Vertical Gradients)", width="stretch")
            sc2.image(res["sobel_y"], caption="Sobel Y (Horizontal Gradients)", width="stretch")
            st.dataframe(pd.DataFrame(list(res["timings_ms"].items()), columns=["Operator", "Latency (ms)"]), width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button("Export Canny PNG", data=array_to_png_bytes(res["canny"]), file_name="canny_edges.png", mime="image/png", width="stretch")
        d2.download_button("Export Contours PNG", data=array_to_png_bytes(res["contour_overlay"]), file_name="contour_overlay.png", mime="image/png", width="stretch")

# ===========================================================================
# 09 / MORPHOLOGY
# ===========================================================================
elif page == "Morphological Operations":
    page_header(
        "MODULE 09 / STRUCTURAL FILTERING",
        "Morphological Operations",
        "Erosion, Dilation, Opening, and Closing with a live structuring-element matrix visualizer and configurable iterations.",
    )
    rgb, meta = ensure_active_image("morph")
    if rgb is not None:
        c_ctrl, c_k = st.columns([2, 1])
        with c_ctrl:
            with st.container(border=True):
                cc1, cc2 = st.columns(2)
                k_size = cc1.slider("Kernel Size (odd)", 1, 21, 5, 2)
                k_shape = cc2.selectbox("Structuring Element", ["ellipse", "rectangular", "cross"])
                cc3, cc4 = st.columns(2)
                iters = cc3.slider("Iterations", 1, 5, 1)
                bin_mode = cc4.checkbox("Apply on Otsu Binary Mask", value=False)
        with c_k:
            st.plotly_chart(plot_kernel_preview(k_size, k_shape), width="stretch")

        res = apply_morphology(rgb, kernel_size=k_size, shape=k_shape, iterations=iters, apply_on_binary=bin_mode)
        mc = st.columns(4)
        mc[0].image(res["erosion"], caption=f"Erosion  ·  {res['timings_ms']['Erosion']} ms", width="stretch")
        mc[1].image(res["dilation"], caption=f"Dilation  ·  {res['timings_ms']['Dilation']} ms", width="stretch")
        mc[2].image(res["opening"], caption=f"Opening  ·  {res['timings_ms']['Opening']} ms", width="stretch")
        mc[3].image(res["closing"], caption=f"Closing  ·  {res['timings_ms']['Closing']} ms", width="stretch")

# ===========================================================================
# 10 / FEATURE VECTORS
# ===========================================================================
elif page == "Feature Extraction":
    page_header(
        "MODULE 10 / QUANTITATIVE DESCRIPTORS",
        "Feature Extraction",
        "Intensity moments, GLCM co-occurrence texture metrics, Shannon entropy, and contour geometry exported in tabular CSV format.",
    )
    rgb, meta = ensure_active_image("feat")
    if rgb is not None:
        glcm_d = st.slider("GLCM Pixel Offset Distance", 1, 5, 1)
        feat_dict, feat_df, diag = extract_features(rgb, image_name=meta.get("filename", "xray"), glcm_distance=glcm_d)
        st.session_state["latest_features"] = feat_dict
        st.session_state["latest_features_df"] = feat_df

        c_left, c_right = st.columns([1.35, 1])
        with c_left:
            st.dataframe(feat_df, width="stretch", hide_index=True)
            st.download_button(
                "Export Feature Vector CSV",
                data=diag["flat_csv_df"].to_csv(index=False).encode("utf-8"),
                file_name=f"features_{Path(meta.get('filename', 'xray')).stem}.csv",
                mime="text/csv",
                type="primary",
            )
        with c_right:
            st.image(diag["overlay"], caption="Contour & Bounding Box Inspection", width="stretch")
            if diag["shape_valid"]:
                st.caption(diag["shape_note"])
            else:
                clinical_notice(diag["shape_note"], "Shape Guard")

            # Compact normalized polar profile of key intensity & texture metrics
            radar_keys = ["Mean Intensity", "Std Deviation", "GLCM Contrast", "GLCM Energy", "GLCM Homogeneity", "Image Entropy"]
            scales = [255.0, 128.0, 50.0, 1.0, 1.0, 8.0]
            r_vals = [min(1.0, float(feat_dict[k]) / sc) for k, sc in zip(radar_keys, scales)]
            fr = go.Figure(go.Scatterpolar(
                r=r_vals + [r_vals[0]],
                theta=radar_keys + [radar_keys[0]],
                fill="toself",
                fillcolor="rgba(56,189,248,0.18)",
                line=dict(color="#38BDF8", width=2),
            ))
            fr.update_layout(
                polar=dict(bgcolor="#0E131A", radialaxis=dict(visible=True, range=[0, 1], gridcolor="#222C3A"), angularaxis=dict(gridcolor="#222C3A", color="#94A3B8")),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94A3B8", family="IBM Plex Mono", size=10),
                title=dict(text="Normalized DIP Fingerprint", font=dict(color="#E6EDF3", size=12, family="IBM Plex Sans"), x=0.04),
                height=300,
                margin=dict(l=40, r=40, t=42, b=30),
                showlegend=False,
            )
            st.plotly_chart(fr, width="stretch")

# ===========================================================================
# 11 / DIAGNOSTIC CLASSIFICATION (WITH DUAL-MODEL CONSENSUS!)
# ===========================================================================
elif page == "AI Fracture Classification":
    page_header(
        "MODULE 11 / DECISION SUPPORT COCKPIT",
        "Bone Fracture Classification (Classical ML)",
        "Extracts 1,615 engineered DIP descriptors (Intensity, GLCM, LBP, Sobel/Canny, 2D FFT, HOG) and evaluates SVM (RBF) and Random Forest with dual-model consensus.",
    )
    clinical_notice(MEDICAL_DISCLAIMER, "Research Prototype")

    avail = list_available_models()
    if not avail:
        st.warning("No trained ML bundles detected in `saved_models/`. Run Module 12 (Model Training) first.")
    rgb, meta = ensure_active_image("cls")
    if rgb is not None and avail:
        c1, c2, c3, c4 = st.columns([1.8, 1.3, 1.2, 1.1])
        chosen_model = c1.selectbox("Primary Model", list(avail.keys()))
        dual_mode = c2.checkbox("Dual-Model Consensus", value=(len(avail) >= 2), disabled=(len(avail) < 2))
        extra_clahe = c3.checkbox("Extra CLAHE Boost", value=False)
        run_btn = c4.button("Run Classification", type="primary", width="stretch")

        input_img = to_rgb(apply_clahe(rgb, clip_limit=2.0, tile_grid_size=8)[0]) if extra_clahe else rgb

        if run_btn:
            with st.spinner("Extracting 1,615 DIP descriptors and computing class probabilities..."):
                try:
                    primary = classify_xray(input_img, chosen_model)
                    primary["used_clahe"] = extra_clahe
                    st.session_state["latest_prediction"] = primary
                    st.session_state["processed_image"] = input_img
                    if dual_mode and len(avail) >= 2:
                        st.session_state["dual_predictions"] = {
                            m: (primary if m == chosen_model else classify_xray(input_img, m)) for m in avail
                        }
                    else:
                        st.session_state["dual_predictions"] = None
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

        pred = st.session_state["latest_prediction"]
        duals = st.session_state["dual_predictions"]

        if pred is not None:
            consensus_html = ""
            if duals and len(duals) >= 2:
                preds_set = {p["predicted_class"] for p in duals.values()}
                if len(preds_set) == 1:
                    consensus_html = '<span class="consensus-badge-ok">CONSENSUS: MODELS AGREE</span>'
                else:
                    consensus_html = '<span class="consensus-badge-diff">DIVERGENT: REVIEW DIFFERENTIALS</span>'

            true_lbl = f'<span>GROUND TRUTH <b>{meta["true_class"]}</b></span>' if meta.get("true_class") else ""
            st.markdown(
                f"""
                <div class="verdict-panel">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                        <div class="verdict-label">PRIMARY PREDICTION · {pred['model_name']}</div>
                        {consensus_html}
                    </div>
                    <div class="verdict-class">{pred['predicted_class']}</div>
                    <div class="verdict-meta">
                        <span>CONFIDENCE <b>{pred['confidence_pct']:.2f}%</b></span>
                        <span>LATENCY <b>{pred['inference_time_ms']:.1f} ms</b></span>
                        <span>FEATURES <b>{pred.get('n_features', 'N/A')}</b></span>
                        <span>CLASSES <b>{pred['num_classes']}</b></span>
                        {true_lbl}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            v1, v2 = st.columns([1, 1.45])
            with v1:
                st.image(input_img, caption="Model Input Radiograph" + (" (Extra CLAHE)" if extra_clahe else ""), width="stretch")
                top3 = pd.DataFrame(pred["probabilities"][:3])[["class_display", "percent"]]
                top3.columns = ["Top-3 Differential", "Prob (%)"]
                st.dataframe(top3, width="stretch", hide_index=True)

            with v2:
                if duals and len(duals) >= 2:
                    # Overlaid dual-model probability chart!
                    mnames = list(duals.keys())
                    cls_order = [d["class_display"] for d in duals[mnames[0]]["probabilities"][::-1]]
                    p_fig = go.Figure()
                    clrs = ["#38BDF8", "#10B981"]
                    for idx, mn in enumerate(mnames):
                        pmap = {d["class_display"]: d["percent"] for d in duals[mn]["probabilities"]}
                        p_fig.add_trace(go.Bar(
                            y=cls_order,
                            x=[pmap.get(c, 0.0) for c in cls_order],
                            name=mn,
                            orientation="h",
                            marker_color=clrs[idx % len(clrs)],
                        ))
                    style_plotly(p_fig, "Dual-Model Probability Comparison (%)", height=430)
                    p_fig.update_layout(barmode="group", xaxis_title="Probability (%)", margin=dict(l=170, r=20, t=42, b=40))
                    st.plotly_chart(p_fig, width="stretch")
                else:
                    prob_df = pd.DataFrame(pred["probabilities"]).sort_values("percent", ascending=True)
                    p_fig = go.Figure(go.Bar(
                        x=prob_df["percent"],
                        y=prob_df["class_display"],
                        orientation="h",
                        text=[f"{v:.2f}%" for v in prob_df["percent"]],
                        textposition="outside",
                        marker=dict(color=prob_df["percent"], colorscale=[[0.0, "#1E293B"], [0.5, "#0284C7"], [1.0, "#38BDF8"]]),
                    ))
                    style_plotly(p_fig, "Predicted Class Probabilities (%)", height=420)
                    p_fig.update_layout(xaxis_range=[0, max(108, prob_df["percent"].max() + 18)], margin=dict(l=170, r=24, t=42, b=40))
                    st.plotly_chart(p_fig, width="stretch")

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Export Prediction JSON",
                data=dict_to_json_bytes(duals if duals else pred),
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
                "Export Diagnostic PDF",
                data=pdf_bytes,
                file_name=f"OrthoView_Report_{Path(meta.get('filename', 'xray')).stem}.pdf",
                mime="application/pdf",
                width="stretch",
            )

# ===========================================================================
# 12 / MODEL TRAINING
# ===========================================================================
elif page == "Model Training":
    page_header(
        "MODULE 12 / TRAINING CONSOLE",
        "Classical ML Training Pipeline",
        "Extract 1,615 DIP features and train leak-free scikit-learn SVM (RBF + PCA) or balanced Random Forest classifiers with StratifiedGroupKFold CV.",
    )
    if DATASET_DIR is None:
        st.info(
            "Local `Dataset/` is not mounted in Streamlit Community Cloud. Retrain locally on Windows with:\n"
            "```powershell\npython models/train_model.py --model both --cv-folds 5\n```"
        )
    else:
        st.caption(f"Connected corpus: `{DATASET_DIR}`  ·  Engine: scikit-learn CPU pipeline (no GPU / no deep learning)")
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns(4)
            m_choice = c1.selectbox("Classifier", ["svm_rbf", "random_forest"], format_func=lambda k: "SVM (RBF Kernel)" if k == "svm_rbf" else "Random Forest Classifier")
            cv_folds = c2.slider("Group CV Folds", 3, 7, 5)
            include_hog = c3.checkbox("Include HOG", value=True)
            use_cw = c4.checkbox("Balanced Class Weights", value=True)

            p1, p2, p3 = st.columns(3)
            clean_dups = p1.checkbox("Drop Conflicting Train MD5s", value=True)
            svm_c = p2.number_input("SVM C", 0.1, 50.0, 3.0, step=0.5, disabled=(m_choice != "svm_rbf"))
            pca_n = p3.slider("PCA Components", 30, 250, 120, 10, disabled=(m_choice != "svm_rbf"))
            rf_trees = st.slider("Random Forest Trees", 100, 600, 300, 50) if m_choice == "random_forest" else 300

            if st.button("Execute Training & Unseen Test Eval", type="primary"):
                from models.train_model import train_and_evaluate

                prog = st.progress(0.0, text="Initializing...")
                status_box = st.empty()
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
                        progress_callback=lambda f, msg: prog.progress(min(max(f, 0.0), 1.0), text=msg),
                    )
                    tm = res["metrics"]["test_metrics"]
                    status_box.success(
                        f"Completed in {res['metrics']['training_time_sec']}s  |  "
                        f"CV Acc: {res['metrics']['cv_accuracy_mean']*100:.2f}%  |  "
                        f"Test Acc: {tm['accuracy']*100:.2f}%  |  Weighted F1: {tm['f1_weighted']*100:.2f}%"
                    )
                except Exception as exc:
                    status_box.error(f"Training error: {exc}")

# ===========================================================================
# 13 / MODEL EVALUATION
# ===========================================================================
elif page == "Model Evaluation":
    page_header(
        "MODULE 13 / QUANTITATIVE BENCHMARKS",
        "Model Evaluation & Comparison",
        "Interactive unseen-test confusion matrices, One-vs-Rest ROC curves, StratifiedGroupKFold variance, Gini feature importance, and leakage-free validation.",
    )
    metrics_map = get_all_loaded_metrics()
    if not metrics_map:
        st.warning("No evaluation JSONs found. Train SVM or Random Forest first.")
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
                "Macro AUC": tm.get("roc_auc_macro"),
                "Leak-Free Acc (%)": round(dd["accuracy"] * 100, 2) if dd else None,
                "Time (s)": payload.get("training_time_sec"),
            })
        cmp_df = pd.DataFrame(cmp_rows)
        st.dataframe(cmp_df, width="stretch", hide_index=True)

        if len(cmp_rows) >= 2:
            melt_df = cmp_df.melt(id_vars=["Model"], value_vars=["CV Acc (%)", "Test Acc (%)", "Prec (W %)", "Rec (W %)", "F1 (W %)"], var_name="Metric", value_name="Score")
            fc = px.bar(melt_df, x="Metric", y="Score", color="Model", barmode="group", color_discrete_sequence=["#38BDF8", "#10B981"])
            style_plotly(fc, "SVM (RBF) vs Random Forest — Unseen Test Comparison", height=320)
            st.plotly_chart(fc, width="stretch")

        sel_model = st.selectbox("Inspect Model", list(metrics_map.keys()))
        payload = metrics_map[sel_model]
        tm = payload["test_metrics"]
        dd = payload.get("deduplicated_test_metrics")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Test Acc", f"{tm['accuracy']*100:.2f}%", delta=f"{(tm['accuracy']-1/12)*100:+.1f}% vs chance")
        k2.metric("Precision (W)", f"{tm['precision_weighted']*100:.2f}%")
        k3.metric("Recall (W)", f"{tm['recall_weighted']*100:.2f}%")
        k4.metric("F1 (W)", f"{tm['f1_weighted']*100:.2f}%")
        k5.metric("Macro AUC", f"{tm['roc_auc_macro']:.3f}" if tm.get("roc_auc_macro") is not None else "N/A")

        if dd:
            clinical_notice(
                f"Excluding {payload.get('leaked_test_samples', 0)} test files whose exact MD5 appeared in train leaves N={dd['num_samples']} unique studies: "
                f"Accuracy = {dd['accuracy']*100:.2f}%, Weighted F1 = {dd['f1_weighted']*100:.2f}%, Macro AUC = {dd.get('roc_auc_macro')}.",
                "Leakage-Free Check",
            )

        t_cm, t_roc, t_cv, t_rep, t_imp = st.tabs(["Confusion Matrix", "ROC Curves", "Cross-Validation", "Per-Class Report", "Feature Importance"])
        with t_cm:
            norm_cm = st.checkbox("Normalize rows (Recall %)", value=False)
            st.plotly_chart(plot_interactive_confusion_matrix(tm["confusion_matrix"], tm["class_names"], f"{sel_model} — Unseen Test Matrix", normalize=norm_cm), width="stretch")
        with t_roc:
            roc_info = tm.get("roc", {})
            if roc_info.get("available"):
                st.plotly_chart(plot_interactive_roc(roc_info, sel_model), width="stretch")
            else:
                st.info("ROC curves unavailable.")
        with t_cv:
            cv_sum = get_model_cv_summary(sel_model)
            if cv_sum:
                st.plotly_chart(plot_interactive_cv(cv_sum, sel_model), width="stretch")
        with t_rep:
            rep_df = report_dict_to_dataframe(tm["classification_report"])
            st.dataframe(rep_df, width="stretch", hide_index=True)
            st.download_button("Export Report CSV", data=rep_df.to_csv(index=False).encode("utf-8"), file_name=f"classification_report_{payload['model_key']}.csv", mime="text/csv")
        with t_imp:
            top_feats = payload.get("top_features", [])
            if top_feats:
                st.plotly_chart(plot_interactive_importance(top_feats, sel_model), width="stretch")
                st.dataframe(pd.DataFrame(top_feats), width="stretch", hide_index=True)
            else:
                pv = payload.get("hyperparameters", {}).get("pca_explained_variance")
                st.info(
                    "SVM-RBF operates on PCA-compressed orthogonal components rather than tree splits. "
                    + (f"Retained explained variance: {pv*100:.2f}%. " if pv else "")
                    + "Switch to Random Forest Classifier to inspect Gini importances."
                )

# ===========================================================================
# 14 / EXPORTS & PDF
# ===========================================================================
elif page == "Results and Reports":
    page_header(
        "MODULE 14 / ARTIFACT EXPORT",
        "Results & Academic PDF Generation",
        "Download real-time generated project PDF reports, processed PNG radiographs, extracted feature CSVs, and evaluation JSON payloads.",
    )
    metrics_map = get_all_loaded_metrics()
    summary = st.session_state["dataset_summary"]
    pred = st.session_state["latest_prediction"]
    feats = st.session_state["latest_features"]
    proc_img = st.session_state["processed_image"]
    orig_img = st.session_state["active_image"]

    with st.container(border=True):
        st.markdown("##### Complete Academic PDF Report")
        st.caption("Includes dataset integrity audit, actual unseen-test SVM & Random Forest metrics, leakage-free subset check, latest prediction, and DIP features.")
        pdf_bytes = generate_pdf_report(
            dataset_summary=summary,
            model_metrics_map=metrics_map,
            latest_prediction=pred,
            latest_features=feats,
            latest_image_meta=st.session_state["active_image_meta"],
            sample_image=orig_img,
        )
        st.download_button("Generate & Download PDF Report", data=pdf_bytes, file_name="DSC4019_OrthoView_DIP_Report.pdf", mime="application/pdf", type="primary")

    d1, d2, d3 = st.columns(3)
    with d1:
        with st.container(border=True):
            st.markdown("**Processed Radiograph**")
            if proc_img is not None:
                st.download_button("Download PNG", data=array_to_png_bytes(proc_img), file_name="processed_xray.png", mime="image/png", width="stretch")
            else:
                st.caption("Process an image first.")
    with d2:
        with st.container(border=True):
            st.markdown("**DIP Features (CSV)**")
            if feats is not None:
                st.download_button("Download CSV", data=pd.DataFrame([feats]).to_csv(index=False).encode("utf-8"), file_name="extracted_features.csv", mime="text/csv", width="stretch")
            else:
                st.caption("Run Feature Extraction first.")
    with d3:
        with st.container(border=True):
            st.markdown("**Dataset Audit (JSON)**")
            if summary is not None:
                st.download_button("Download JSON", data=dict_to_json_bytes(summary), file_name="dataset_summary.json", mime="application/json", width="stretch")
            else:
                st.caption("No dataset audit loaded.")

    d4, d5 = st.columns(2)
    with d4:
        with st.container(border=True):
            st.markdown("**Evaluation Metrics (JSON)**")
            if metrics_map:
                st.download_button("Download Metrics JSON", data=dict_to_json_bytes(metrics_map), file_name="model_evaluation_results.json", mime="application/json", width="stretch")
    with d5:
        with st.container(border=True):
            st.markdown("**Per-Class Reports (CSV)**")
            for mname, mdata in metrics_map.items():
                rdf = report_dict_to_dataframe(mdata["test_metrics"]["classification_report"])
                st.download_button(f"Download {mname} CSV", data=rdf.to_csv(index=False).encode("utf-8"), file_name=f"report_{mdata['model_key']}.csv", mime="text/csv", width="stretch")

# ===========================================================================
# 15 / SYSTEM SPEC
# ===========================================================================
elif page == "About the Project":
    page_header(
        "MODULE 15 / ARCHITECTURE & SPEC",
        "System Specification",
        f"{APP_TITLE} — {COURSE_CODE}",
    )
    a1, a2 = st.columns(2)
    with a1:
        with st.container(border=True):
            st.markdown("##### Abstract & Scope")
            st.markdown(
                "An M.Tech Data Science mini-project coupling classical **Digital Image Processing** "
                "(spatial filtering, CLAHE, histogram densitometry, 2D DFT frequency analysis, JPEG rate-distortion, "
                "edge/contour segmentation, morphology, GLCM/LBP/HOG feature extraction) with **Classical Machine Learning** "
                "(`SVM` RBF kernel + PCA-120 and balanced `Random Forest`) inside a clinical-style Streamlit workstation. "
                "Zero deep learning frameworks are used."
            )
    with a2:
        with st.container(border=True):
            st.markdown("##### Engineering Stack")
            spec_df = pd.DataFrame([
                ("UI & Interactive Viewers", "Streamlit, Custom Obsidian PACS CSS, HTML5 Curtain Slider"),
                ("Visualization", "Plotly (Interactive 2D/3D/Heatmaps), Matplotlib"),
                ("Image Processing", "OpenCV Headless, Pillow, Scikit-image, SciPy, NumPy"),
                ("Classical ML", "Scikit-learn (SVC, PCA, RandomForest), Joblib"),
                ("Reporting", "FPDF2, Pandas CSV, JSON"),
                ("Deployment", "GitHub + Streamlit Community Cloud"),
            ], columns=["Layer", "Technologies"])
            st.dataframe(spec_df, width="stretch", hide_index=True)
    clinical_notice(MEDICAL_DISCLAIMER, "Academic Disclaimer")
