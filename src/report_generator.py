"""
report_generator.py – Enhanced Clinical PDF Report Generator
==============================================================
Generates a multi‑page PDF report with all explainability maps.
"""

import io
import os
import tempfile
from datetime import datetime
from typing import Optional, Dict, Any
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image as RLImage, HRFlowable, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

# Colour palette
BLUE       = colors.HexColor("#1d4ed8")
LIGHT_BLUE = colors.HexColor("#eff6ff")
RED        = colors.HexColor("#dc2626")
GREEN      = colors.HexColor("#16a34a")
AMBER      = colors.HexColor("#d97706")
GRAY       = colors.HexColor("#64748b")
LIGHT_GRAY = colors.HexColor("#f1f5f9")
DARK       = colors.HexColor("#1a2332")
BORDER     = colors.HexColor("#e2e8f0")


def generate_enhanced_pdf_report(
    patient_name: str,
    patient_age: Optional[int],
    patient_gender: str,
    scan_date: str,
    result_label: str,
    tumor_type: str,
    confidence: float,
    risk_level: str,
    explanation: str,
    action: str,
    doctor_notes: str,
    pil_img: Image.Image,
    overlay_img: Optional[Image.Image] = None,
    lime_fig: Optional[plt.Figure] = None,
    shap_fig: Optional[plt.Figure] = None,
    probs_dict: Optional[Dict[str, float]] = None,
    flagged: bool = False,
    threshold: float = 0.7
) -> bytes:
    """
    Generate a comprehensive clinical PDF report.

    Args:
        patient_name, age, gender, scan_date: patient demographics
        result_label: e.g., "Glioma Tumor"
        tumor_type: raw class string (e.g., "glioma")
        confidence: 0-100 percentage
        risk_level: "High Risk", "Medium Risk", "Normal"
        explanation: clinical explanation text
        action: recommended action
        doctor_notes: optional notes
        pil_img: original MRI image
        overlay_img: Grad-CAM overlay (optional)
        lime_fig: LIME explanation matplotlib figure (optional)
        shap_fig: SHAP explanation matplotlib figure (optional)
        probs_dict: class probabilities {class: percentage}
        flagged: whether prediction flagged for review
        threshold: confidence threshold used

    Returns:
        PDF bytes ready for download.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm, bottomMargin=2*cm
    )

    # ----- Styles ------------------------------------------------------------
    styles = getSampleStyleSheet()
    def S(name, **kw):
        return ParagraphStyle(name, parent=styles['Normal'], **kw)

    s_hospital = S("hospital", fontSize=9, textColor=GRAY, alignment=TA_RIGHT)
    s_title    = S("title", fontSize=22, textColor=DARK, fontName="Helvetica-Bold", leading=26)
    s_h2       = S("h2", fontSize=12, textColor=BLUE, fontName="Helvetica-Bold",
                   spaceBefore=12, spaceAfter=6)
    s_body     = S("body", fontSize=10, textColor=DARK, leading=16)
    s_center   = S("center", fontSize=10, textColor=GRAY, alignment=TA_CENTER)
    s_result   = S("result", fontSize=16, textColor=DARK, fontName="Helvetica-Bold",
                   alignment=TA_CENTER)
    s_conf     = S("conf", fontSize=13, fontName="Helvetica-Bold", alignment=TA_CENTER)
    s_disc     = S("disc", fontSize=8, textColor=AMBER, leading=13)
    s_flag     = S("flag", fontSize=12, textColor=RED, fontName="Helvetica-Bold",
                   alignment=TA_CENTER, spaceAfter=10)

    risk_color = {"High Risk": RED, "Medium Risk": AMBER, "Normal": GREEN}.get(risk_level, BLUE)

    story = []

    # ----- Header -------------------------------------------------------------
    header_data = [[
        Paragraph("<b>NeuroScan AI</b><br/><font size=8 color='#64748b'>Brain MRI Analysis System</font>", s_title),
        Paragraph(f"Report generated: {datetime.now().strftime('%d %b %Y, %H:%M')}<br/>"
                  f"<font color='#64748b'>AI‑Assisted Diagnostic Report</font>", s_hospital),
    ]]
    header_tbl = Table(header_data, colWidths=["60%","40%"])
    header_tbl.setStyle(TableStyle([("VALIGN", (0,0),(-1,-1), "MIDDLE"), ("BOTTOMPADDING",(0,0),(-1,-1), 10)]))
    story.append(header_tbl)
    story.append(HRFlowable(width="100%", thickness=2, color=BLUE, spaceAfter=14, spaceBefore=4))

    # ----- Flagged Warning ----------------------------------------------------
    if flagged:
        story.append(Paragraph(
            f"⚠️  LOW CONFIDENCE PREDICTION  ({confidence:.1f}% &lt; {threshold*100:.0f}%)  –  MANDATORY REVIEW REQUIRED",
            s_flag
        ))
        story.append(Spacer(1, 6))

    # ----- Patient Information ------------------------------------------------
    story.append(Paragraph("PATIENT INFORMATION", s_h2))
    patient_data = [
        ["Patient Name",  patient_name or "—", "Scan Date", str(scan_date) if scan_date else datetime.now().strftime("%d %b %Y")],
        ["Age",           str(patient_age) + " years" if patient_age else "—", "Gender", patient_gender or "—"],
        ["Doctor Notes",  doctor_notes or "—", "", ""],
    ]
    pt = Table(patient_data, colWidths=["22%","28%","22%","28%"])
    pt.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(0,-1), LIGHT_GRAY), ("BACKGROUND",   (2,0),(2,-2), LIGHT_GRAY),
        ("FONTNAME",     (0,0),(0,-1), "Helvetica-Bold"), ("FONTNAME",     (2,0),(2,-2), "Helvetica-Bold"),
        ("FONTSIZE",     (0,0),(-1,-1), 9), ("TEXTCOLOR",    (0,0),(0,-1), GRAY),
        ("TEXTCOLOR",    (2,0),(2,-2), GRAY), ("TEXTCOLOR",    (1,0),(-1,-1), DARK),
        ("ROWBACKGROUNDS",(0,0),(-1,-1), [colors.white, colors.white]),
        ("BOX",          (0,0),(-1,-1), 1, BORDER), ("INNERGRID",    (0,0),(-1,-1), 0.5, BORDER),
        ("PADDING",      (0,0),(-1,-1), 8), ("SPAN",         (1,2),(3,2)),
    ]))
    story.append(pt)
    story.append(Spacer(1, 14))

    # ----- AI Analysis Result -------------------------------------------------
    story.append(Paragraph("AI ANALYSIS RESULT", s_h2))
    res_bg = {"High Risk": colors.HexColor("#fef2f2"),
              "Medium Risk": colors.HexColor("#fffbeb"),
              "Normal": colors.HexColor("#f0fdf4")}.get(risk_level, LIGHT_BLUE)

    result_data = [[
        Paragraph(result_label, s_result),
        Paragraph(f"Confidence: {confidence:.1f}%", s_conf),
        Paragraph(f'<font color="{risk_color.hexval()}">Risk Level: {risk_level}</font>', s_conf),
    ]]
    rt = Table(result_data, colWidths=["40%","30%","30%"])
    rt.setStyle(TableStyle([
        ("BACKGROUND",   (0,0),(-1,-1), res_bg), ("BOX", (0,0),(-1,-1), 1.5, risk_color),
        ("INNERGRID",    (0,0),(-1,-1), 0.5, BORDER), ("VALIGN", (0,0),(-1,-1), "MIDDLE"),
        ("PADDING",      (0,0),(-1,-1), 12),
    ]))
    story.append(rt)
    story.append(Spacer(1, 10))

    # Explanation & Action
    story.append(Paragraph("CLINICAL EXPLANATION", s_h2))
    story.append(Paragraph(explanation, s_body))
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>Recommended Action:</b> {action}", s_body))
    story.append(Spacer(1, 14))

    # ----- Probability Breakdown ----------------------------------------------
    if probs_dict:
        story.append(Paragraph("CLASS PROBABILITY BREAKDOWN", s_h2))
        prob_rows = [["Tumor Class", "Probability", "Indicator"]]
        for cls, pct in sorted(probs_dict.items(), key=lambda x: x[1], reverse=True):
            bar_w = int(pct * 0.9)
            bar_str = "█" * (bar_w // 5) + "░" * ((100 - bar_w) // 5)
            prob_rows.append([cls.capitalize(), f"{pct:.1f}%", bar_str[:18]])
        pb = Table(prob_rows, colWidths=["30%","20%","50%"])
        pb.setStyle(TableStyle([
            ("BACKGROUND", (0,0),(-1,0), BLUE), ("TEXTCOLOR", (0,0),(-1,0), colors.white),
            ("FONTNAME",   (0,0),(-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0),(-1,-1), 9),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, LIGHT_GRAY]),
            ("BOX", (0,0),(-1,-1), 1, BORDER), ("INNERGRID", (0,0),(-1,-1), 0.5, BORDER),
            ("PADDING", (0,0),(-1,-1), 7),
        ]))
        story.append(pb)
        story.append(Spacer(1, 14))

    # ----- MRI Scan Images (Original + Grad-CAM) ------------------------------
    story.append(Paragraph("MRI SCAN IMAGES", s_h2))
    tmp_files = []
    img_cells = []

    for label_txt, img in [("Original MRI Scan", pil_img),
                             ("AI Heatmap (Grad‑CAM)", overlay_img)]:
        if img is None:
            continue
        tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        img.convert("RGB").resize((300,300)).save(tmp.name)
        tmp_files.append(tmp.name)
        rl_img = RLImage(tmp.name, width=7*cm, height=7*cm)
        img_cells.append([rl_img, Paragraph(f"<b>{label_txt}</b>", s_center)])

    if img_cells:
        if len(img_cells) == 2:
            image_data = [[img_cells[0][0], img_cells[1][0]],
                          [img_cells[0][1], img_cells[1][1]]]
            it = Table(image_data, colWidths=["50%","50%"])
        else:
            image_data = [[img_cells[0][0]], [img_cells[0][1]]]
            it = Table(image_data, colWidths=["50%"])
        it.setStyle(TableStyle([
            ("ALIGN", (0,0),(-1,-1), "CENTER"), ("VALIGN", (0,0),(-1,-1), "MIDDLE"),
            ("BOX", (0,0),(-1,-1), 1, BORDER), ("INNERGRID", (0,0),(-1,-1), 0.5, BORDER),
            ("PADDING", (0,0),(-1,-1), 8),
        ]))
        story.append(it)
        story.append(Spacer(1, 14))

    # ----- Explainability Maps (LIME + SHAP) ----------------------------------
    if lime_fig or shap_fig:
        story.append(PageBreak())
        story.append(Paragraph("EXPLAINABILITY MAPS", s_h2))
        story.append(Spacer(1, 8))

        explainability_data = []
        row = []

        if lime_fig:
            tmp_lime = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            lime_fig.savefig(tmp_lime.name, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(lime_fig)
            tmp_files.append(tmp_lime.name)
            rl_lime = RLImage(tmp_lime.name, width=8*cm, height=8*cm)
            row.append(rl_lime)
            row.append(Paragraph("<b>LIME Explanation</b><br/>"
                                 "Highlights superpixels that most influenced the prediction.",
                                 s_center))
        else:
            row.append("")
            row.append("")

        if shap_fig:
            tmp_shap = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
            shap_fig.savefig(tmp_shap.name, dpi=150, bbox_inches='tight', facecolor='white')
            plt.close(shap_fig)
            tmp_files.append(tmp_shap.name)
            rl_shap = RLImage(tmp_shap.name, width=8*cm, height=8*cm)
            if lime_fig:
                # Add second row
                explainability_data.append(row)
                row = []
            row.append(rl_shap)
            row.append(Paragraph("<b>SHAP Attribution</b><br/>"
                                 "Shows pixel‑level feature importance (red = positive influence).",
                                 s_center))
        else:
            if lime_fig:
                explainability_data.append(row)

        if row:
            explainability_data.append(row)

        if explainability_data:
            col_widths = ["50%","50%"] if len(explainability_data[0])==4 else ["100%","100%"]
            et = Table(explainability_data, colWidths=col_widths)
            et.setStyle(TableStyle([
                ("ALIGN", (0,0),(-1,-1), "CENTER"), ("VALIGN", (0,0),(-1,-1), "MIDDLE"),
                ("TOPPADDING", (0,0),(-1,-1), 6), ("BOTTOMPADDING", (0,0),(-1,-1), 6),
            ]))
            story.append(et)

    # ----- Disclaimer ---------------------------------------------------------
    story.append(Spacer(1, 14))
    story.append(HRFlowable(width="100%", thickness=1, color=BORDER, spaceBefore=8, spaceAfter=8))
    story.append(Paragraph(
        "⚠  DISCLAIMER: This report is generated by an AI‑assisted system and is intended "
        "to support, not replace, clinical diagnosis. All results must be reviewed and "
        "confirmed by a qualified medical professional. NeuroScan AI is a diagnostic aid tool.",
        s_disc
    ))

    # ----- Build PDF ----------------------------------------------------------
    doc.build(story)

    # Cleanup temp files
    for f in tmp_files:
        try:
            os.unlink(f)
        except Exception:
            pass

    buf.seek(0)
    return buf.getvalue()