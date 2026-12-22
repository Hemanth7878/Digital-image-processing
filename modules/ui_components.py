"""Custom clinical radiology PACS UI components, CSS, and interactive Plotly viewers.

Designed for a clean, restrained, engineering-grade medical imaging workstation aesthetic
(obsidian surfaces, hairline borders, monospace telemetry, zero decorative emoji clutter).
"""
from __future__ import annotations

import base64
import io
from typing import Any

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from modules.preprocessing import to_grayscale

# ---------------------------------------------------------------------------
# Color tokens — Obsidian PACS palette
# ---------------------------------------------------------------------------
PALETTE = {
    "bg": "#090C10",
    "surface": "#0E131A",
    "panel": "#131922",
    "panel_hover": "#18202C",
    "border": "#222C3A",
    "border_strong": "#334155",
    "text": "#E6EDF3",
    "text_muted": "#8B98A9",
    "text_dim": "#5C6878",
    "accent": "#38BDF8",       # Surgical ice-blue
    "accent_dim": "#0C2D42",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "violet": "#818CF8",
}

LUT_OPTIONS = [
    "Grayscale",
    "Inverted (Bone Dark)",
    "Bone LUT",
    "Inferno",
    "Cividis",
    "Plasma",
]

# ---------------------------------------------------------------------------
# Workstation CSS (overrides default Streamlit chrome into a crisp PACS UI)
# ---------------------------------------------------------------------------
WORKSTATION_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

:root {{
    --bg: {PALETTE['bg']};
    --surface: {PALETTE['surface']};
    --panel: {PALETTE['panel']};
    --border: {PALETTE['border']};
    --border-strong: {PALETTE['border_strong']};
    --text: {PALETTE['text']};
    --muted: {PALETTE['text_muted']};
    --dim: {PALETTE['text_dim']};
    --accent: {PALETTE['accent']};
    --emerald: {PALETTE['emerald']};
    --amber: {PALETTE['amber']};
    --rose: {PALETTE['rose']};
    --mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}}

html, body, .stApp {{
    font-family: var(--sans);
    background-color: var(--bg);
    color: var(--text);
}}

/* Tighter, intentional main workspace padding */
.block-container {{
    padding-top: 1.4rem !important;
    padding-bottom: 3rem !important;
    max-width: 1420px;
}}

/* Remove default Streamlit header bar background & decorate lightly */
header[data-testid="stHeader"] {{
    background: rgba(9, 12, 16, 0.85) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid rgba(34, 44, 58, 0.45);
}}

/* ---------------- Sidebar Command Rail ---------------- */
section[data-testid="stSidebar"] {{
    background: {PALETTE['surface']} !important;
    border-right: 1px solid {PALETTE['border']} !important;
}}
section[data-testid="stSidebar"] .block-container {{
    padding-top: 1.1rem !important;
    padding-left: 0.85rem !important;
    padding-right: 0.85rem !important;
}}

/* Turn default st.radio into flat Linear-style navigation items (hide circles!) */
section[data-testid="stSidebar"] div[role="radiogroup"] {{
    gap: 2px !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    background: transparent !important;
    border: 1px solid transparent !important;
    border-left: 2px solid transparent !important;
    border-radius: 6px !important;
    padding: 7px 10px !important;
    margin: 0 !important;
    transition: background 0.14s ease, border-color 0.14s ease, color 0.14s ease !important;
    cursor: pointer !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
    display: none !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(56, 189, 248, 0.06) !important;
    border-color: rgba(34, 44, 58, 0.8) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
    background: rgba(56, 189, 248, 0.10) !important;
    border: 1px solid rgba(56, 189, 248, 0.25) !important;
    border-left: 2px solid {PALETTE['accent']} !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
    font-size: 0.835rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.005em !important;
    color: {PALETTE['text_muted']} !important;
    margin: 0 !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
    color: {PALETTE['text']} !important;
    font-weight: 600 !important;
}}

/* Sidebar brand block */
.pacs-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 6px 14px 6px;
    border-bottom: 1px solid {PALETTE['border']};
    margin-bottom: 12px;
}}
.pacs-brand-mark {{
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: linear-gradient(135deg, #0C2D42 0%, #101A28 100%);
    border: 1px solid rgba(56, 189, 248, 0.45);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.pacs-brand-title {{
    font-size: 0.96rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: {PALETTE['text']};
    line-height: 1.1;
}}
.pacs-brand-sub {{
    font-family: var(--mono);
    font-size: 0.66rem;
    color: {PALETTE['accent']};
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-top: 2px;
}}
.pacs-nav-label {{
    font-family: var(--mono);
    font-size: 0.64rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {PALETTE['text_dim']};
    padding: 10px 10px 4px 10px;
}}

/* ---------------- Top PACS Telemetry Strip ---------------- */
.pacs-topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 8px 14px;
    margin-bottom: 18px;
    font-family: var(--mono);
    font-size: 0.72rem;
    color: {PALETTE['text_muted']};
}}
.pacs-topbar-group {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 14px;
}}
.pacs-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-right: 6px;
}}
.pacs-dot-ok {{ background: {PALETTE['emerald']}; box-shadow: 0 0 8px rgba(16,185,129,0.65); }}
.pacs-dot-warn {{ background: {PALETTE['amber']}; }}
.pacs-chip {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['border']};
    border-radius: 4px;
    padding: 2px 7px;
    color: {PALETTE['text']};
    font-size: 0.7rem;
}}

/* ---------------- Page Header ---------------- */
.pacs-header {{
    border-bottom: 1px solid {PALETTE['border']};
    padding-bottom: 14px;
    margin-bottom: 20px;
}}
.pacs-eyebrow {{
    font-family: var(--mono);
    font-size: 0.68rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {PALETTE['accent']};
    margin-bottom: 5px;
}}
.pacs-title {{
    font-size: 1.65rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: {PALETTE['text']};
    margin: 0;
    line-height: 1.2;
}}
.pacs-subtitle {{
    color: {PALETTE['text_muted']};
    font-size: 0.89rem;
    margin-top: 5px;
    max-width: 78ch;
}}

/* ---------------- Overview Architectural Hero ---------------- */
.ov-hero {{
    background:
        linear-gradient(rgba(56, 189, 248, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.03) 1px, transparent 1px),
        linear-gradient(135deg, #0D1520 0%, #0A0F16 65%, #09121B 100%);
    background-size: 28px 28px, 28px 28px, 100% 100%;
    border: 1px solid {PALETTE['border']};
    border-radius: 10px;
    padding: 28px 32px;
    margin-bottom: 18px;
    position: relative;
}}
.ov-title {{
    font-size: 2.05rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    line-height: 1.15;
    margin: 6px 0 10px 0;
}}
.ov-desc {{
    color: #94A3B8;
    font-size: 0.94rem;
    line-height: 1.55;
    max-width: 70ch;
    margin: 0;
}}
.ov-meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 18px;
}}
.ov-tag {{
    font-family: var(--mono);
    font-size: 0.7rem;
    color: #CBD5E1;
    background: rgba(19, 25, 34, 0.9);
    border: 1px solid {PALETTE['border_strong']};
    padding: 4px 10px;
    border-radius: 4px;
    letter-spacing: 0.02em;
}}

/* ---------------- Telemetry Stat Cards ---------------- */
.stat-card {{
    background: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 16px 18px;
    height: 100%;
}}
.stat-label {{
    font-family: var(--mono);
    font-size: 0.67rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {PALETTE['text_muted']};
    margin-bottom: 8px;
}}
.stat-value {{
    font-family: var(--mono);
    font-size: 1.62rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}}
.stat-foot {{
    font-size: 0.75rem;
    color: {PALETTE['text_dim']};
    margin-top: 6px;
}}
.stat-foot strong {{
    color: {PALETTE['accent']};
    font-weight: 500;
}}

/* ---------------- Clinical Surfaces & Notices ---------------- */
.surface-card {{
    background: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 16px 20px;
    margin-bottom: 14px;
}}
.clinical-notice {{
    background: rgba(245, 158, 11, 0.06);
    border: 1px solid rgba(245, 158, 11, 0.25);
    border-left: 3px solid {PALETTE['amber']};
    border-radius: 6px;
    padding: 10px 14px;
    color: #FCD34D;
    font-size: 0.81rem;
    line-height: 1.45;
    margin: 12px 0 16px 0;
}}
.clinical-notice strong {{
    font-family: var(--mono);
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-right: 6px;
}}

/* ---------------- Pipeline Architecture Strip ---------------- */
.pipe-grid {{
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 8px;
    margin: 10px 0 22px 0;
}}
@media (max-width: 980px) {{
    .pipe-grid {{ grid-template-columns: repeat(2, 1fr); }}
}}
.pipe-node {{
    background: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-top: 2px solid {PALETTE['accent']};
    border-radius: 6px;
    padding: 12px 12px;
}}
.pipe-num {{
    font-family: var(--mono);
    font-size: 0.64rem;
    color: {PALETTE['accent']};
    letter-spacing: 0.1em;
}}
.pipe-name {{
    font-size: 0.84rem;
    font-weight: 600;
    color: {PALETTE['text']};
    margin: 3px 0;
}}
.pipe-detail {{
    font-size: 0.72rem;
    color: {PALETTE['text_muted']};
    line-height: 1.35;
}}

/* ---------------- Diagnostic Verdict Panel ---------------- */
.verdict-panel {{
    background: linear-gradient(135deg, #0E1926 0%, #0A111A 100%);
    border: 1px solid rgba(56, 189, 248, 0.4);
    border-left: 3px solid {PALETTE['accent']};
    border-radius: 8px;
    padding: 20px 24px;
    margin-bottom: 16px;
}}
.verdict-label {{
    font-family: var(--mono);
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {PALETTE['accent']};
}}
.verdict-class {{
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #F8FAFC;
    margin: 4px 0 8px 0;
    line-height: 1.15;
}}
.verdict-meta {{
    display: flex;
    flex-wrap: wrap;
    gap: 18px;
    font-family: var(--mono);
    font-size: 0.76rem;
    color: {PALETTE['text_muted']};
}}
.verdict-meta b {{
    color: {PALETTE['text']};
    font-weight: 600;
}}
.consensus-badge-ok {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 0.68rem;
    padding: 3px 8px;
    border-radius: 4px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.4);
    color: #6EE7B7;
}}
.consensus-badge-diff {{
    display: inline-block;
    font-family: var(--mono);
    font-size: 0.68rem;
    padding: 3px 8px;
    border-radius: 4px;
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.4);
    color: #FCD34D;
}}

/* ---------------- Refined Streamlit Native Widgets ---------------- */
div[data-testid="stMetric"] {{
    background: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    padding: 12px 14px;
}}
div[data-testid="stMetricLabel"] p {{
    font-family: var(--mono) !important;
    font-size: 0.67rem !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: {PALETTE['text_muted']} !important;
}}
div[data-testid="stMetricValue"] {{
    font-family: var(--mono) !important;
    font-size: 1.38rem !important;
    font-weight: 600 !important;
    color: #F8FAFC !important;
}}
div[data-testid="stTabs"] button[role="tab"] {{
    font-family: var(--mono);
    font-size: 0.74rem;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 8px 14px;
    color: {PALETTE['text_muted']};
}}
div[data-testid="stTabs"] button[aria-selected="true"] {{
    color: {PALETTE['accent']} !important;
    border-bottom-color: {PALETTE['accent']} !important;
}}
div.stButton > button[kind="primary"] {{
    background: {PALETTE['accent']} !important;
    color: #06131C !important;
    font-weight: 600 !important;
    border: 1px solid {PALETTE['accent']} !important;
    border-radius: 6px !important;
}}
div.stButton > button[kind="primary"]:hover {{
    background: #7DD3FC !important;
    border-color: #7DD3FC !important;
}}
div.stButton > button[kind="secondary"], div.stDownloadButton > button {{
    background: {PALETTE['panel']} !important;
    color: {PALETTE['text']} !important;
    border: 1px solid {PALETTE['border_strong']} !important;
    border-radius: 6px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}}
div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {{
    border-color: {PALETTE['accent']} !important;
    color: {PALETTE['accent']} !important;
}}
div[data-testid="stDataFrame"] {{
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
    overflow: hidden;
}}
div[data-testid="stExpander"] {{
    background: {PALETTE['surface']};
    border: 1px solid {PALETTE['border']};
    border-radius: 8px;
}}
.sidebar-status-box {{
    background: {PALETTE['panel']};
    border: 1px solid {PALETTE['border']};
    border-radius: 6px;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 0.69rem;
    color: {PALETTE['text_muted']};
    line-height: 1.75;
    margin-top: 10px;
}}
.sidebar-status-box b {{
    color: {PALETTE['text']};
}}
</style>
"""


def inject_workstation_css() -> None:
    st.markdown(WORKSTATION_CSS, unsafe_allow_html=True)


def render_sidebar_brand() -> None:
    st.markdown(
        """
        <div class="pacs-brand">
            <div class="pacs-brand-mark">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M17 10c.7-.7 1.69 0 2.5 0a2.5 2.5 0 1 0 0-5 .5.5 0 0 1-.5-.5 2.5 2.5 0 1 0-5 0c0 .81.7 1.8 0 2.5l-7 7c-.7.7-1.69 0-2.5 0a2.5 2.5 0 0 0 0 5c.28 0 .5.22.5.5a2.5 2.5 0 1 0 5 0c0-.81-.7-1.8 0-2.5Z"/>
                </svg>
            </div>
            <div>
                <div class="pacs-brand-title">OrthoView DIP</div>
                <div class="pacs-brand-sub">DSC4019 · Workstation</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_topbar(
    active_meta: dict[str, Any] | None,
    ds_connected: bool,
    models_ready: int,
    models_total: int,
) -> None:
    """Render the persistent slim PACS telemetry header strip."""
    if active_meta:
        fname = str(active_meta.get("filename", "unnamed"))[:28]
        study_html = (
            f'<span>STUDY <span class="pacs-chip">{fname}</span></span>'
            f'<span>DIM <span class="pacs-chip">{active_meta.get("width","?")}×{active_meta.get("height","?")}</span></span>'
            f'<span>MODE <span class="pacs-chip">{active_meta.get("mode","?")}</span></span>'
            f'<span>μ={active_meta.get("mean_intensity","?")} · σ={active_meta.get("std_intensity","?")}</span>'
        )
    else:
        study_html = '<span>STUDY <span class="pacs-chip">NO ACTIVE RADIOGRAPH</span></span>'

    ds_dot = "pacs-dot-ok" if ds_connected else "pacs-dot-warn"
    ds_txt = "DATASET LOCAL" if ds_connected else "CLOUD MODE"
    m_dot = "pacs-dot-ok" if models_ready == models_total else "pacs-dot-warn"

    st.markdown(
        f"""
        <div class="pacs-topbar">
            <div class="pacs-topbar-group">{study_html}</div>
            <div class="pacs-topbar-group">
                <span><span class="pacs-dot {ds_dot}"></span>{ds_txt}</span>
                <span><span class="pacs-dot {m_dot}"></span>ML {models_ready}/{models_total} READY</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="pacs-header">
            <div class="pacs-eyebrow">{eyebrow}</div>
            <h1 class="pacs-title">{title}</h1>
            <div class="pacs-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def stat_card(label: str, value: str, foot: str = "") -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clinical_notice(text: str, label: str = "Notice") -> None:
    st.markdown(
        f'<div class="clinical-notice"><strong>{label}</strong>{text}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Radiological Colormap / LUT helper
# ---------------------------------------------------------------------------
def apply_colormap_lut(image: np.ndarray, lut_name: str = "Grayscale") -> np.ndarray:
    """Apply clinical visualization LUT to a 2D grayscale or RGB image (display only)."""
    gray = to_grayscale(image)
    if lut_name == "Grayscale":
        return gray
    if lut_name == "Inverted (Bone Dark)":
        return cv2.bitwise_not(gray)
    cmap_map = {
        "Bone LUT": cv2.COLORMAP_BONE,
        "Inferno": cv2.COLORMAP_INFERNO,
        "Cividis": cv2.COLORMAP_CIVIDIS,
        "Plasma": cv2.COLORMAP_PLASMA,
    }
    cmap = cmap_map.get(lut_name)
    if cmap is None:
        return gray
    bgr = cv2.applyColorMap(gray, cmap)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Interactive HTML5 Before/After Curtain Comparison Slider
# ---------------------------------------------------------------------------
def _encode_png_b64(img: np.ndarray, max_dim: int = 900) -> tuple[str, int, int]:
    arr = np.clip(img, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr).convert("RGB")
    pil.thumbnail((max_dim, max_dim))
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, pil.width, pil.height


def render_before_after_slider(
    before_img: np.ndarray,
    after_img: np.ndarray,
    before_label: str = "ORIGINAL",
    after_label: str = "PROCESSED",
    height: int = 440,
    widget_id: str = "ba1",
) -> None:
    """Render a smooth draggable Before/After X-ray comparison slider (no external deps)."""
    # Align sizes so both images stack pixel-accurately
    b_rgb = np.clip(before_img, 0, 255).astype(np.uint8)
    a_rgb = np.clip(after_img, 0, 255).astype(np.uint8)
    if b_rgb.ndim == 2:
        b_rgb = cv2.cvtColor(b_rgb, cv2.COLOR_GRAY2RGB)
    if a_rgb.ndim == 2:
        a_rgb = cv2.cvtColor(a_rgb, cv2.COLOR_GRAY2RGB)
    if b_rgb.shape[:2] != a_rgb.shape[:2]:
        a_rgb = cv2.resize(a_rgb, (b_rgb.shape[1], b_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    b_b64, w, h = _encode_png_b64(b_rgb, max_dim=960)
    a_b64, _, _ = _encode_png_b64(a_rgb, max_dim=960)
    cid = f"cmp_{widget_id}"

    html = f"""
    <!doctype html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; user-select: none; -webkit-user-select: none; }}
      body {{ background: #090C10; font-family: 'IBM Plex Mono', ui-monospace, monospace; overflow: hidden; }}
      .frame {{
        position: relative;
        width: 100%;
        height: {height}px;
        background:
          linear-gradient(45deg, #0D1219 25%, transparent 25%),
          linear-gradient(-45deg, #0D1219 25%, transparent 25%),
          linear-gradient(45deg, transparent 75%, #0D1219 75%),
          linear-gradient(-45deg, transparent 75%, #0D1219 75%);
        background-size: 16px 16px;
        background-position: 0 0, 0 8px, 8px -8px, -8px 0;
        background-color: #090C10;
        border: 1px solid #222C3A;
        border-radius: 8px;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        cursor: ew-resize;
      }}
      .stage {{
        position: relative;
        width: 100%;
        height: 100%;
      }}
      .stage img {{
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: contain;
        pointer-events: none;
      }}
      .after-wrap {{
        position: absolute;
        inset: 0;
        clip-path: inset(0 0 0 50%);
      }}
      .handle {{
        position: absolute;
        top: 0;
        bottom: 0;
        left: 50%;
        width: 2px;
        background: #38BDF8;
        box-shadow: 0 0 12px rgba(56, 189, 248, 0.75);
        transform: translateX(-50%);
        pointer-events: none;
      }}
      .knob {{
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background: #090C10;
        border: 1.5px solid #38BDF8;
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.7);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #38BDF8;
        font-size: 13px;
        font-weight: 700;
      }}
      .badge {{
        position: absolute;
        top: 10px;
        padding: 3px 9px;
        border-radius: 4px;
        font-size: 10px;
        font-weight: 600;
        letter-spacing: 0.08em;
        background: rgba(9, 12, 16, 0.82);
        border: 1px solid #222C3A;
        color: #CBD5E1;
        pointer-events: none;
        backdrop-filter: blur(4px);
      }}
      .badge-l {{ left: 10px; }}
      .badge-r {{ right: 10px; color: #38BDF8; border-color: rgba(56, 189, 248, 0.35); }}
      .hint {{
        position: absolute;
        bottom: 10px;
        left: 50%;
        transform: translateX(-50%);
        font-size: 10px;
        letter-spacing: 0.06em;
        color: #8B98A9;
        background: rgba(9, 12, 16, 0.78);
        border: 1px solid #222C3A;
        border-radius: 999px;
        padding: 3px 10px;
        pointer-events: none;
      }}
    </style>
    </head>
    <body>
      <div class="frame" id="{cid}">
        <div class="stage">
          <img src="data:image/png;base64,{b_b64}" alt="before" />
          <div class="after-wrap" id="{cid}_after">
            <img src="data:image/png;base64,{a_b64}" alt="after" />
          </div>
          <div class="handle" id="{cid}_handle"><div class="knob">‹›</div></div>
        </div>
        <div class="badge badge-l">{before_label}</div>
        <div class="badge badge-r">{after_label}</div>
        <div class="hint" id="{cid}_pct">SPLIT 50% · DRAG TO COMPARE</div>
      </div>
      <script>
        (function() {{
          const box = document.getElementById("{cid}");
          const after = document.getElementById("{cid}_after");
          const handle = document.getElementById("{cid}_handle");
          const pctEl = document.getElementById("{cid}_pct");
          let active = false;
          function setPos(clientX) {{
            const rect = box.getBoundingClientRect();
            let pct = ((clientX - rect.left) / rect.width) * 100;
            pct = Math.max(0, Math.min(100, pct));
            after.style.clipPath = `inset(0 0 0 ${{pct}}%)`;
            handle.style.left = pct + "%";
            pctEl.textContent = `SPLIT ${{Math.round(pct)}}% · DRAG TO COMPARE`;
          }}
          box.addEventListener("pointerdown", e => {{ active = true; box.setPointerCapture(e.pointerId); setPos(e.clientX); }});
          box.addEventListener("pointermove", e => {{ if (active) setPos(e.clientX); }});
          box.addEventListener("pointerup", () => {{ active = false; }});
          box.addEventListener("pointercancel", () => {{ active = false; }});
        }})();
      </script>
    </body>
    </html>
    """
    if hasattr(st, "iframe"):
        st.iframe(html, height=height + 6)
    else:
        components.html(html, height=height + 6)


# ---------------------------------------------------------------------------
# Advanced Interactive Plotly Scientific Visualizations
# ---------------------------------------------------------------------------
def style_plotly(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color="#E6EDF3", size=13.5, family="IBM Plex Sans"), x=0.01, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["surface"],
        font=dict(color=PALETTE["text_muted"], family="IBM Plex Mono", size=11),
        height=height,
        margin=dict(l=48, r=24, t=44, b=44),
        xaxis=dict(gridcolor="#1B2430", linecolor=PALETTE["border"], zerolinecolor="#1B2430"),
        yaxis=dict(gridcolor="#1B2430", linecolor=PALETTE["border"], zerolinecolor="#1B2430"),
        legend=dict(bgcolor="rgba(14,19,26,0.85)", bordercolor=PALETTE["border"], borderwidth=1),
        hoverlabel=dict(bgcolor="#131922", bordercolor=PALETTE["accent"], font=dict(color="#E6EDF3", family="IBM Plex Mono", size=11)),
    )
    return fig


def plot_difference_heatmap(orig: np.ndarray, proc: np.ndarray, title: str = "Absolute Pixel Delta |Processed - Original|") -> go.Figure:
    g1 = to_grayscale(orig).astype(np.float32)
    g2 = to_grayscale(proc)
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_LINEAR)
    diff = np.abs(g2.astype(np.float32) - g1)
    # Downsample large images for crisp responsive Plotly rendering
    max_s = 280
    if max(diff.shape) > max_s:
        scale = max_s / max(diff.shape)
        diff = cv2.resize(diff, (max(1, int(diff.shape[1] * scale)), max(1, int(diff.shape[0] * scale))))
    fig = go.Figure(
        data=go.Heatmap(
            z=np.flipud(diff),
            colorscale=[[0.0, "#090C10"], [0.35, "#0C4A6E"], [0.7, "#38BDF8"], [1.0, "#F43F5E"]],
            colorbar=dict(title="Δpx", thickness=12, tickfont=dict(size=10)),
            hovertemplate="x=%{x} y=%{y}<br>|Δ|=%{z:.1f}<extra></extra>",
        )
    )
    style_plotly(fig, title, height=340)
    fig.update_layout(xaxis_showticklabels=False, yaxis_showticklabels=False, margin=dict(l=14, r=14, t=40, b=14))
    return fig


def plot_intensity_line_profile(image: np.ndarray, row_ratio: float = 0.5, label: str = "Original") -> tuple[go.Figure, np.ndarray]:
    """Return Plotly intensity profile along a horizontal scanline + annotated radiograph."""
    gray = to_grayscale(image)
    h, w = gray.shape
    row_idx = int(np.clip(round(row_ratio * (h - 1)), 0, h - 1))
    profile = gray[row_idx, :]

    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.line(annotated, (0, row_idx), (w - 1, row_idx), (56, 189, 248), max(1, h // 180))

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.arange(w),
        y=profile,
        mode="lines",
        line=dict(color=PALETTE["accent"], width=1.6),
        fill="tozeroy",
        fillcolor="rgba(56, 189, 248, 0.12)",
        name=label,
        hovertemplate="x=%{x} px<br>I=%{y}<extra></extra>",
    ))
    style_plotly(fig, f"Horizontal Scanline Profile — Row {row_idx}/{h-1} ({int(row_ratio*100)}%)", height=270)
    fig.update_layout(xaxis_title="Horizontal Position (px)", yaxis_title="Intensity (0–255)", yaxis_range=[0, 260])
    return fig, annotated


def plot_interactive_histogram(gray: np.ndarray, eq: np.ndarray | None = None, clahe: np.ndarray | None = None) -> go.Figure:
    x = np.arange(256)
    fig = go.Figure()
    h_orig = cv2.calcHist([to_grayscale(gray)], [0], None, [256], [0, 256]).ravel()
    fig.add_trace(go.Scatter(x=x, y=h_orig, name="Original", line=dict(color="#8B98A9", width=1.6), fill="tozeroy", fillcolor="rgba(139,152,169,0.12)"))
    if eq is not None:
        h_eq = cv2.calcHist([to_grayscale(eq)], [0], None, [256], [0, 256]).ravel()
        fig.add_trace(go.Scatter(x=x, y=h_eq, name="Hist. Equalized", line=dict(color="#F59E0B", width=1.5)))
    if clahe is not None:
        h_cl = cv2.calcHist([to_grayscale(clahe)], [0], None, [256], [0, 256]).ravel()
        fig.add_trace(go.Scatter(x=x, y=h_cl, name="CLAHE", line=dict(color="#38BDF8", width=1.8), fill="tozeroy", fillcolor="rgba(56,189,248,0.10)"))
    style_plotly(fig, "Overlaid Pixel Intensity Distribution (0–255)", height=340)
    fig.update_layout(xaxis_title="Intensity Level", yaxis_title="Pixel Count", xaxis_range=[0, 255])
    return fig


def plot_fft_3d_surface(mag_spec: np.ndarray) -> go.Figure:
    """Interactive 3D log-magnitude DFT spectrum plot."""
    ds = cv2.resize(mag_spec.astype(np.float32), (80, 80), interpolation=cv2.INTER_AREA)
    fig = go.Figure(
        data=[go.Surface(
            z=ds,
            colorscale=[[0.0, "#090C10"], [0.4, "#0C4A6E"], [0.75, "#38BDF8"], [1.0, "#E0F2FE"]],
            showscale=False,
            hovertemplate="u=%{x} v=%{y}<br>log|F|=%{z:.0f}<extra></extra>",
        )]
    )
    fig.update_layout(
        title=dict(text="3D DFT Log-Magnitude Spectrum (drag to orbit)", font=dict(color="#E6EDF3", size=13, family="IBM Plex Sans"), x=0.02),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PALETTE["text_muted"], family="IBM Plex Mono", size=10),
        height=400,
        margin=dict(l=0, r=0, t=38, b=0),
        scene=dict(
            xaxis=dict(title="u", backgroundcolor="#0E131A", gridcolor="#1E293B", showticklabels=False),
            yaxis=dict(title="v", backgroundcolor="#0E131A", gridcolor="#1E293B", showticklabels=False),
            zaxis=dict(title="Mag", backgroundcolor="#090C10", gridcolor="#1E293B"),
            camera=dict(eye=dict(x=1.45, y=1.45, z=1.1)),
        ),
    )
    return fig


def plot_kernel_preview(ksize: int, shape: str) -> go.Figure:
    k = max(1, int(ksize) | 1)
    stype = {"rectangular": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}.get(shape.lower(), cv2.MORPH_ELLIPSE)
    mat = cv2.getStructuringElement(stype, (k, k))
    fig = go.Figure(data=go.Heatmap(
        z=mat,
        colorscale=[[0.0, "#0E131A"], [1.0, "#38BDF8"]],
        showscale=False,
        xgap=2,
        ygap=2,
        hovertemplate="row=%{y} col=%{x}<br>weight=%{z}<extra></extra>",
    ))
    style_plotly(fig, f"Kernel {k}×{k} ({shape.title()})", height=220)
    fig.update_layout(
        xaxis=dict(showticklabels=False, scaleanchor="y"),
        yaxis=dict(showticklabels=False, autorange="reversed"),
        margin=dict(l=12, r=12, t=36, b=12),
    )
    return fig


def plot_interactive_confusion_matrix(cm: list[list[int]], class_names: list[str], title: str, normalize: bool = False) -> go.Figure:
    mat = np.asarray(cm, dtype=np.float64)
    if normalize:
        rs = mat.sum(axis=1, keepdims=True)
        disp = np.divide(mat, rs, out=np.zeros_like(mat), where=rs != 0) * 100.0
        txt = [[f"{v:.0f}%" for v in row] for row in disp]
        c_title = "Recall %"
    else:
        disp = mat
        txt = [[f"{int(v)}" for v in row] for row in mat]
        c_title = "Count"
    short = [c.replace(" fracture", "").replace(" Fracture", "") for c in class_names]
    fig = go.Figure(data=go.Heatmap(
        z=disp,
        x=short,
        y=short,
        text=txt,
        texttemplate="%{text}",
        textfont=dict(size=10, family="IBM Plex Mono"),
        colorscale=[[0.0, "#0E131A"], [0.45, "#0C4A6E"], [0.8, "#0284C7"], [1.0, "#38BDF8"]],
        colorbar=dict(title=c_title, thickness=12),
        hovertemplate="True: %{y}<br>Pred: %{x}<br>Value: %{text}<extra></extra>",
    ))
    style_plotly(fig, title, height=520)
    fig.update_layout(
        xaxis=dict(title="Predicted Class", tickangle=-35, side="bottom"),
        yaxis=dict(title="True Class", autorange="reversed"),
        margin=dict(l=110, r=24, t=44, b=100),
    )
    return fig


def plot_interactive_roc(roc_data: dict[str, Any], model_name: str) -> go.Figure:
    fig = go.Figure()
    colors = ["#38BDF8", "#10B981", "#F59E0B", "#F43F5E", "#818CF8", "#2DD4BF", "#FB923C", "#A78BFA", "#60A5FA", "#34D399", "#FBBF24", "#E879F9"]
    for i, (cname, cdata) in enumerate(roc_data.get("curves", {}).items()):
        short = cname.replace(" fracture", "").replace(" Fracture", "")
        fig.add_trace(go.Scatter(
            x=cdata["fpr"], y=cdata["tpr"],
            mode="lines",
            name=f"{short} ({cdata['auc']:.3f})",
            line=dict(color=colors[i % len(colors)], width=1.8),
            hovertemplate=f"{short}<br>FPR=%{{x:.3f}} TPR=%{{y:.3f}}<extra></extra>",
        ))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.500)", line=dict(color="#475569", dash="dash", width=1.2)))
    m_auc = roc_data.get("macro_auc")
    style_plotly(fig, f"{model_name} — One-vs-Rest ROC Curves (Macro AUC = {m_auc:.3f})" if m_auc else f"{model_name} — ROC Curves", height=460)
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", xaxis_range=[0, 1], yaxis_range=[0, 1.02])
    return fig


def plot_interactive_cv(cv_summary: dict[str, Any], model_name: str) -> go.Figure:
    folds = cv_summary.get("folds", [])
    accs = [v * 100 for v in cv_summary.get("fold_accuracy", [])]
    f1s = [v * 100 for v in cv_summary.get("fold_f1_weighted", [])]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Accuracy %", x=folds, y=accs, marker_color="#38BDF8", text=[f"{v:.1f}%" for v in accs], textposition="outside"))
    fig.add_trace(go.Bar(name="Weighted F1 %", x=folds, y=f1s, marker_color="#10B981", text=[f"{v:.1f}%" for v in f1s], textposition="outside"))
    mean_acc = cv_summary.get("mean_accuracy", 0) * 100
    fig.add_hline(y=mean_acc, line_dash="dot", line_color="#F59E0B", annotation_text=f"Mean Acc {mean_acc:.1f}%", annotation_font_color="#F59E0B")
    style_plotly(fig, f"{model_name} — StratifiedGroupKFold Cross-Validation", height=340)
    fig.update_layout(barmode="group", yaxis_title="Score (%)", yaxis_range=[0, max(accs + f1s + [20]) + 16])
    return fig


def plot_interactive_importance(top_features: list[dict[str, Any]], model_name: str) -> go.Figure:
    items = list(reversed(top_features[:20]))
    fig = go.Figure(go.Bar(
        x=[d["importance"] for d in items],
        y=[d["feature"] for d in items],
        orientation="h",
        marker=dict(color=[d["importance"] for d in items], colorscale=[[0.0, "#0C4A6E"], [1.0, "#38BDF8"]]),
        hovertemplate="%{y}: %{x:.5f}<extra></extra>",
    ))
    style_plotly(fig, f"{model_name} — Top 20 DIP Feature Importances (Gini)", height=480)
    fig.update_layout(xaxis_title="Gini Importance", margin=dict(l=155, r=24, t=44, b=40))
    return fig
