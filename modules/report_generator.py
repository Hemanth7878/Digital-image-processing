"""Downloadable PDF, CSV, and JSON report generation using real execution results."""
from __future__ import annotations

import datetime
import io
import json
from typing import Any

import numpy as np
from fpdf import FPDF
from PIL import Image

from config import APP_TITLE, COURSE_CODE, MEDICAL_DISCLAIMER


def _safe_text(val: Any) -> str:
    """Convert any text into Latin-1 safe string for default FPDF core fonts."""
    s = str(val)
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00d7": "x",
        "\u2192": "->",
        "\u2194": "<->",
        "\u00b2": "^2",
        "\u03c0": "pi",
        "\u2022": "-",
        "\u2265": ">=",
        "\u2264": "<=",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)
    return s.encode("latin-1", "replace").decode("latin-1")


class AcademicReportPDF(FPDF):
    def header(self) -> None:
        self.set_fill_color(11, 22, 48)
        self.rect(0, 0, 210, 18, "F")
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(241, 245, 249)
        self.set_xy(10, 5)
        self.cell(0, 8, _safe_text(f"{APP_TITLE}  |  {COURSE_CODE}"), align="L")
        self.ln(14)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, _safe_text(f"Academic Research Prototype - Page {self.page_no()}"), align="C")


def generate_pdf_report(
    dataset_summary: dict[str, Any] | None = None,
    model_metrics_map: dict[str, dict[str, Any]] | None = None,
    latest_prediction: dict[str, Any] | None = None,
    latest_features: dict[str, Any] | None = None,
    latest_image_meta: dict[str, Any] | None = None,
    sample_image: np.ndarray | None = None,
) -> bytes:
    """Build a structured PDF project report from actual runtime results."""
    pdf = AcademicReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    def mcell(text: str, h: float = 5.2, border: int = 0, fill: bool = False) -> None:
        pdf.set_x(pdf.l_margin)
        w = pdf.w - pdf.l_margin - pdf.r_margin
        pdf.multi_cell(w, h, _safe_text(text), border=border, fill=fill, new_x="LMARGIN", new_y="NEXT")

    # Title banner
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(15, 30, 61)
    mcell(APP_TITLE, h=8)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.cell(0, 6, _safe_text(f"Course: {COURSE_CODE}   |   Generated: {ts}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # Disclaimer box
    pdf.set_fill_color(254, 243, 199)
    pdf.set_draw_color(245, 158, 11)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(120, 53, 15)
    mcell(f"NOTICE: {MEDICAL_DISCLAIMER}", h=5.5, border=1, fill=True)
    pdf.ln(5)

    def section_heading(title: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(29, 78, 216)
        pdf.cell(0, 7, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(46, 139, 255)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.5)

    # 1. Dataset summary
    section_heading("1. Dataset Summary & Integrity Audit")
    if dataset_summary:
        lines = [
            f"Total Images: {dataset_summary.get('total_images', 'N/A')}",
            f"Task Type: {dataset_summary.get('task_type', 'N/A')} ({dataset_summary.get('num_classes', 'N/A')} classes)",
            f"Splits Detected: {', '.join(dataset_summary.get('splits_found', [])) or 'N/A'}",
            f"Corrupted / Zero-Byte Files: {dataset_summary.get('corrupted_count', 0)} / {dataset_summary.get('zero_byte_count', 0)}",
            f"Imbalance Ratio (max/min): {dataset_summary.get('imbalance_ratio', 'N/A')}x",
            f"Exact MD5 Duplicate Groups: {dataset_summary.get('dup_groups_count', 0)}",
            f"Cross-Split Duplicate Groups (Train <-> Test Leakage): {dataset_summary.get('cross_split_dup_groups', 0)}",
            f"Cross-Class Conflicting Label Groups: {dataset_summary.get('cross_class_dup_groups', 0)}",
            f"Patient ID Grouping: {dataset_summary.get('patient_id_note', 'Unavailable')}",
        ]
        for ln in lines:
            mcell(f"- {ln}")
        pdf.ln(2)

        class_dist = dataset_summary.get("class_distribution", [])
        if class_dist:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 8.5)
            pdf.set_fill_color(226, 232, 240)
            pdf.cell(72, 6, "Class Name", border=1, fill=True)
            pdf.cell(26, 6, "Train", border=1, fill=True, align="C")
            pdf.cell(26, 6, "Val", border=1, fill=True, align="C")
            pdf.cell(26, 6, "Test", border=1, fill=True, align="C")
            pdf.cell(26, 6, "Total", border=1, fill=True, align="C")
            pdf.ln()
            pdf.set_font("Helvetica", "", 8)
            for row in class_dist:
                pdf.set_x(pdf.l_margin)
                pdf.cell(72, 5.5, _safe_text(row.get("Class", ""))[:36], border=1)
                pdf.cell(26, 5.5, str(row.get("Train", 0)), border=1, align="C")
                pdf.cell(26, 5.5, str(row.get("Val", 0)), border=1, align="C")
                pdf.cell(26, 5.5, str(row.get("Test", 0)), border=1, align="C")
                pdf.cell(26, 5.5, str(row.get("Total", 0)), border=1, align="C")
                pdf.ln()
            pdf.ln(3)
    else:
        mcell("Dataset summary not available in this session.", h=5.5)
        pdf.ln(2)

    # 2. Model Evaluation
    section_heading("2. Classical DIP + ML Model Evaluation (Actual Test Results)")
    if model_metrics_map:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_fill_color(226, 232, 240)
        pdf.cell(56, 6, "Model", border=1, fill=True)
        pdf.cell(22, 6, "Acc", border=1, fill=True, align="C")
        pdf.cell(24, 6, "Prec (W)", border=1, fill=True, align="C")
        pdf.cell(24, 6, "Rec (W)", border=1, fill=True, align="C")
        pdf.cell(22, 6, "F1 (W)", border=1, fill=True, align="C")
        pdf.cell(22, 6, "AUC", border=1, fill=True, align="C")
        pdf.cell(20, 6, "N", border=1, fill=True, align="C")
        pdf.ln()
        pdf.set_font("Helvetica", "", 8)
        for mname, mdata in model_metrics_map.items():
            raw = mdata.get("test_metrics", mdata)
            pdf.set_x(pdf.l_margin)
            pdf.cell(56, 5.8, _safe_text(mname)[:28], border=1)
            pdf.cell(22, 5.8, f"{raw.get('accuracy', 0)*100:.2f}%", border=1, align="C")
            pdf.cell(24, 5.8, f"{raw.get('precision_weighted', 0)*100:.2f}%", border=1, align="C")
            pdf.cell(24, 5.8, f"{raw.get('recall_weighted', 0)*100:.2f}%", border=1, align="C")
            pdf.cell(22, 5.8, f"{raw.get('f1_weighted', 0)*100:.2f}%", border=1, align="C")
            auc_v = raw.get("roc_auc_macro")
            pdf.cell(22, 5.8, f"{auc_v:.3f}" if auc_v is not None else "N/A", border=1, align="C")
            pdf.cell(20, 5.8, str(raw.get("num_samples", "N/A")), border=1, align="C")
            pdf.ln()
            dedup = mdata.get("deduplicated_test_metrics")
            if dedup:
                pdf.set_x(pdf.l_margin)
                pdf.set_font("Helvetica", "I", 7.5)
                pdf.set_text_color(71, 85, 105)
                pdf.cell(
                    190, 5,
                    _safe_text(
                        f"   Leakage-free subset (excl. train MD5 overlaps): N={dedup.get('num_samples')} | "
                        f"Acc={dedup.get('accuracy', 0)*100:.2f}% | F1(W)={dedup.get('f1_weighted', 0)*100:.2f}%"
                    ),
                    border=1,
                )
                pdf.ln()
                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(30, 41, 59)
        pdf.ln(3)
    else:
        mcell("No trained model metrics found yet. Train SVM or Random Forest to populate.", h=5.5)
        pdf.ln(2)

    # 3. Latest Prediction & Image Info
    section_heading("3. Latest X-ray Prediction & Feature Summary")
    if latest_image_meta:
        mcell(
            f"Image: {latest_image_meta.get('filename', 'N/A')} | "
            f"Resolution: {latest_image_meta.get('resolution', 'N/A')} | "
            f"Mode: {latest_image_meta.get('mode', 'N/A')} | "
            f"Size: {latest_image_meta.get('file_size_kb', 'N/A')} KB"
        )
    if latest_prediction:
        mcell(
            f"Model: {latest_prediction.get('model_name', 'N/A')} | "
            f"Predicted Class: {latest_prediction.get('predicted_class', 'N/A')} | "
            f"Confidence: {latest_prediction.get('confidence', 0)*100:.2f}% | "
            f"Inference Time: {latest_prediction.get('inference_time_ms', 'N/A')} ms",
            h=5.5,
        )
    else:
        mcell("No single-image prediction executed in this session.")

    if latest_features:
        pdf.ln(2)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(0, 6, "Extracted DIP Features:", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 8)
        for k, v in latest_features.items():
            if k == "Image":
                continue
            pdf.set_x(pdf.l_margin)
            pdf.cell(65, 5, _safe_text(k), border=1)
            pdf.cell(125, 5, _safe_text(v), border=1)
            pdf.ln()

    if sample_image is not None:
        try:
            pdf.ln(4)
            arr = np.clip(sample_image, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
            pil_img.thumbnail((420, 420))
            tmp_buf = io.BytesIO()
            pil_img.save(tmp_buf, format="PNG")
            tmp_buf.seek(0)
            if pdf.get_y() > 210:
                pdf.add_page()
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(0, 6, "Analyzed X-ray Preview:", new_x="LMARGIN", new_y="NEXT")
            pdf.image(tmp_buf, w=68)
        except Exception:
            pass

    # 4. Limitations
    pdf.ln(4)
    section_heading("4. Limitations & Academic Notes")
    notes = [
        "Predictions are generated from a student research prototype using classical DIP + ML (no deep learning) and cannot substitute for radiologist evaluation.",
        "Dataset audit revealed exact duplicate images across splits and conflicting class labels across web-scraped files; reported leakage-free metrics highlight this effect transparently.",
        "Because structured patient identifiers are absent in filenames, strict patient-level grouping cannot be guaranteed.",
        "Thresholding, edge detection, and morphological operations visualize bone boundaries and intensity discontinuities; they do not independently diagnose medical fractures.",
    ]
    for n in notes:
        mcell(f"- {n}")

    return bytes(pdf.output())


def dict_to_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, indent=2, default=str).encode("utf-8")
