"""
streamlit_app.py  –  NeuroScan AI · Brain MRI Analysis System
=============================================================
Industry‑ready, doctor‑facing interface.
Supports: DICOM, batch processing, LIME/SHAP, threshold flagging,
audit trail, and performance dashboard.
Run:  streamlit run app/streamlit_app.py
"""

import os, sys, io, json, sqlite3, warnings, base64, glob
from datetime import datetime, date
from typing import List, Optional, Dict, Any
import tempfile

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

# -----------------------------------------------------------------------------
# Page config (must be first)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="NeuroScan AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CLEAN, HIGH‑CONTRAST CSS – Text always readable, light background
# -----------------------------------------------------------------------------
st.markdown("""
<style>
/* Import modern font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Main background – soft grey */
.stApp {
    background-color: #f9fafb;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #ffffff;
    border-right: 1px solid #e5e7eb;
}
section[data-testid="stSidebar"] * {
    color: #1f2937 !important;
}

/* Cards */
.med-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.med-card-title {
    font-size: 0.8rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #6b7280;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Result boxes */
.result-positive {
    background: #fef2f2;
    border: 2px solid #fca5a5;
    border-left: 6px solid #dc2626;
    border-radius: 12px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1rem;
}
.result-negative {
    background: #f0fdf4;
    border: 2px solid #86efac;
    border-left: 6px solid #16a34a;
    border-radius: 12px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1rem;
}
.result-title {
    font-size: 1.6rem;
    font-weight: 800;
    margin-bottom: 4px;
    color: #1f2937;
}
.result-sub {
    font-size: 1rem;
    font-weight: 500;
    color: #4b5563;
}

/* Confidence bar */
.conf-wrap { margin: 1rem 0; }
.conf-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.9rem;
    font-weight: 600;
    margin-bottom: 6px;
    color: #374151;
}
.conf-track {
    height: 12px;
    background: #e5e7eb;
    border-radius: 999px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.8s ease-out;
}

/* Stat chips */
.stat-row {
    display: flex;
    gap: 1rem;
    flex-wrap: wrap;
    margin-bottom: 1.2rem;
}
.stat-chip {
    flex: 1;
    min-width: 120px;
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.stat-val {
    font-size: 1.8rem;
    font-weight: 800;
    color: #2563eb;
    font-family: 'Inter', monospace;
}
.stat-name {
    font-size: 0.75rem;
    font-weight: 600;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 5px;
}

/* Badges */
.badge-high {
    background: #fee2e2;
    color: #b91c1c;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.badge-medium {
    background: #fef3c7;
    color: #b45309;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}
.badge-low {
    background: #dcfce7;
    color: #15803d;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #f3f4f6;
    border: 2px dashed #cbd5e1;
    border-radius: 14px;
    padding: 0.5rem;
}
[data-testid="stFileUploader"]:hover {
    border-color: #2563eb;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: #f3f4f6;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
    padding: 4px;
    gap: 4px;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #4b5563;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.85rem;
    border: none;
    padding: 8px 20px;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: #2563eb !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}

/* Buttons */
.stButton > button {
    background: #2563eb !important;
    color: white !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.7rem 1.8rem !important;
    width: 100%;
    transition: all 0.15s !important;
    box-shadow: 0 2px 6px rgba(37,99,235,0.3) !important;
}
.stButton > button:hover {
    background: #1d4ed8 !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(37,99,235,0.4) !important;
}

/* Inputs */
.stTextInput input, .stSelectbox select, .stNumberInput input, .stTextArea textarea {
    border-radius: 8px !important;
    border: 1.5px solid #d1d5db !important;
    background: #ffffff !important;
    color: #1f2937 !important;
    font-size: 0.95rem !important;
}
.stTextInput input:focus, .stSelectbox select:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.1) !important;
}

/* Labels */
.stTextInput label, .stSelectbox label, .stNumberInput label,
.stDateInput label, .stTextArea label {
    font-weight: 700 !important;
    font-size: 0.8rem !important;
    color: #4b5563 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.03em !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: #f9fafb !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    color: #1f2937 !important;
}

/* Disclaimer */
.disclaimer {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    font-size: 0.85rem;
    color: #78350f;
    margin-top: 0.8rem;
    line-height: 1.5;
}

/* Make all text dark enough */
p, div, span, label, h1, h2, h3, h4 {
    color: #1f2937;
}
a {
    color: #2563eb !important;
}
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Database for patient records (original)
# -----------------------------------------------------------------------------
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "neuroscan_records.db")

def init_db():
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS scans (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT,
            patient_age  INTEGER,
            patient_gender TEXT,
            scan_date    TEXT,
            scan_time    TEXT,
            result       TEXT,
            tumor_type   TEXT,
            confidence   REAL,
            risk_level   TEXT,
            doctor_notes TEXT,
            image_b64    TEXT
        )
    """)
    con.commit()
    con.close()

def save_scan(patient_name, patient_age, patient_gender, scan_date,
              result, tumor_type, confidence, risk_level, doctor_notes, image_b64):
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        INSERT INTO scans
          (patient_name, patient_age, patient_gender, scan_date, scan_time,
           result, tumor_type, confidence, risk_level, doctor_notes, image_b64)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, (patient_name, patient_age, patient_gender, str(scan_date),
          datetime.now().strftime("%H:%M"), result, tumor_type,
          confidence, risk_level, doctor_notes, image_b64))
    con.commit()
    con.close()

def load_all_scans():
    con = sqlite3.connect(DB_PATH)
    rows = con.execute("""
        SELECT id, patient_name, patient_age, patient_gender,
               scan_date, scan_time, result, tumor_type, confidence, risk_level
        FROM scans ORDER BY id DESC
    """).fetchall()
    con.close()
    return rows

def load_scan_by_id(scan_id):
    con = sqlite3.connect(DB_PATH)
    row = con.execute("SELECT * FROM scans WHERE id=?", (scan_id,)).fetchone()
    con.close()
    return row

def delete_scan(scan_id):
    con = sqlite3.connect(DB_PATH)
    con.execute("DELETE FROM scans WHERE id=?", (scan_id,))
    con.commit()
    con.close()

init_db()

# -----------------------------------------------------------------------------
# Audit trail database
# -----------------------------------------------------------------------------
AUDIT_DB_PATH = os.path.join(os.path.dirname(__file__), "..", "logs", "audit.db")
os.makedirs(os.path.dirname(AUDIT_DB_PATH), exist_ok=True)

def init_audit_db():
    conn = sqlite3.connect(AUDIT_DB_PATH)
    conn.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            patient_name TEXT,
            patient_age INTEGER,
            patient_gender TEXT,
            image_filename TEXT,
            predicted_class TEXT,
            confidence REAL,
            flagged INTEGER,
            threshold REAL,
            all_probs TEXT,
            doctor_notes TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_prediction_to_audit(patient_info, result, image_filename, threshold):
    conn = sqlite3.connect(AUDIT_DB_PATH)
    conn.execute('''
        INSERT INTO predictions 
        (timestamp, patient_name, patient_age, patient_gender, image_filename,
         predicted_class, confidence, flagged, threshold, all_probs, doctor_notes)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    ''', (
        datetime.now().isoformat(),
        patient_info.get('name'),
        patient_info.get('age'),
        patient_info.get('gender'),
        image_filename,
        result['predicted_class'],
        result['confidence'],
        1 if result.get('flagged') else 0,
        threshold,
        json.dumps(result['probabilities']),
        patient_info.get('notes')
    ))
    conn.commit()
    conn.close()

def get_audit_log():
    conn = sqlite3.connect(AUDIT_DB_PATH)
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_audit_stats():
    conn = sqlite3.connect(AUDIT_DB_PATH)
    cur = conn.cursor()
    total = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    tumor = cur.execute("SELECT COUNT(*) FROM predictions WHERE predicted_class != 'notumor'").fetchone()[0]
    conn.close()
    return total, tumor, total - tumor

init_audit_db()

# -----------------------------------------------------------------------------
# Constants & Helpers
# -----------------------------------------------------------------------------
CLASS_META = {
    "glioma": {
        "label": "Glioma Tumor",
        "risk": "High Risk",
        "badge": "badge-high",
        "color": "#dc2626",
        "icon": "🔴",
        "explanation": (
            "A glioma is a tumour that originates from glial cells. "
            "Immediate consultation with a neuro-oncologist is recommended."
        ),
        "action": "Refer immediately to Neuro-Oncology department.",
    },
    "meningioma": {
        "label": "Meningioma Tumor",
        "risk": "Medium Risk",
        "badge": "badge-medium",
        "color": "#d97706",
        "icon": "🟠",
        "explanation": (
            "A meningioma is a tumour on the membranes surrounding the brain. "
            "Most are benign. Specialist consultation recommended."
        ),
        "action": "Schedule neurosurgery consultation within 2 weeks.",
    },
    "pituitary": {
        "label": "Pituitary Tumor",
        "risk": "Medium Risk",
        "badge": "badge-medium",
        "color": "#0369a1",
        "icon": "🔵",
        "explanation": (
            "A pituitary tumour develops in the pituitary gland. "
            "Endocrinology and neurology assessments are recommended."
        ),
        "action": "Refer to Endocrinology and Neurology.",
    },
    "notumor": {
        "label": "No Tumor Detected",
        "risk": "Normal",
        "badge": "badge-low",
        "color": "#16a34a",
        "icon": "🟢",
        "explanation": "The MRI scan appears normal. Routine follow-up as needed.",
        "action": "No immediate action required.",
    },
}

SAVED_MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
IMG_SIZE = 224
DEFAULT_THRESHOLD = 0.7


def pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def b64_to_pil(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def find_checkpoint():
    for name in ("best_model.pt", "latest_model.pt"):
        p = os.path.join(SAVED_MODELS_DIR, name)
        if os.path.exists(p):
            return p
    return None


def load_class_names():
    p = os.path.join(SAVED_MODELS_DIR, "class_names.json")
    if os.path.exists(p):
        return json.load(open(p))
    return ["glioma", "meningioma", "notumor", "pituitary"]


def confidence_bar(conf, color):
    return f"""
<div class="conf-wrap">
  <div class="conf-label">
    <span>Confidence Level</span>
    <span style="color:{color};">{conf:.1f}%</span>
  </div>
  <div class="conf-track">
    <div class="conf-fill" style="width:{conf}%;background:{color};"></div>
  </div>
</div>"""


# -----------------------------------------------------------------------------
# Model loading (cached)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_predictor(model_arch="efficientnet", ckpt_path=None, threshold=DEFAULT_THRESHOLD):
    if ckpt_path is None:
        ckpt_path = find_checkpoint()
    if not ckpt_path:
        st.error("Model checkpoint not found. Please train the model first.")
        st.stop()

    classes = load_class_names()
    from src.predict import BrainTumorPredictor
    predictor = BrainTumorPredictor(
        model_path=ckpt_path,
        classes_path=os.path.join(SAVED_MODELS_DIR, "class_names.json"),
        model_name=model_arch,
        device='cuda' if __import__('torch').cuda.is_available() else 'cpu',
        img_size=IMG_SIZE,
        confidence_threshold=threshold
    )
    return predictor, classes


# -----------------------------------------------------------------------------
# Enhanced PDF report generator (using src.report_generator)
# -----------------------------------------------------------------------------
def generate_pdf_report(patient_name, patient_age, patient_gender, scan_date,
                        result_label, tumor_type, confidence, risk_level,
                        explanation, action, doctor_notes,
                        pil_img, overlay_img=None, lime_fig=None, shap_fig=None,
                        probs_dict=None, flagged=False, threshold=0.7):
    from src.report_generator import generate_enhanced_pdf_report
    return generate_enhanced_pdf_report(
        patient_name=patient_name,
        patient_age=patient_age,
        patient_gender=patient_gender,
        scan_date=scan_date,
        result_label=result_label,
        tumor_type=tumor_type,
        confidence=confidence,
        risk_level=risk_level,
        explanation=explanation,
        action=action,
        doctor_notes=doctor_notes,
        pil_img=pil_img,
        overlay_img=overlay_img,
        lime_fig=lime_fig,
        shap_fig=shap_fig,
        probs_dict=probs_dict,
        flagged=flagged,
        threshold=threshold
    )


# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="display:flex;align-items:center;gap:12px;padding:0.5rem 0 1.2rem;">
          <div style="font-size:2rem;">🧠</div>
          <div>
            <div style="font-size:1.2rem;font-weight:800;color:#1f2937;">NeuroScan AI</div>
            <div style="font-size:0.75rem;font-weight:600;color:#6b7280;text-transform:uppercase;letter-spacing:0.08em;">
              Brain MRI Analysis
            </div>
          </div>
        </div>
        <hr style="margin:0 0 1rem 0;">
        """, unsafe_allow_html=True)

        page = st.radio(
            "Navigation",
            ["🔬  Analyse MRI Scan",
             "📋  Patient Records",
             "📊  Reports & History",
             "ℹ️  How To Use"],
            label_visibility="collapsed"
        )

        st.markdown("<hr>", unsafe_allow_html=True)

        ckpt = find_checkpoint()
        if ckpt:
            st.markdown("""
            <div style="background:#f0fdf4;border:1px solid #86efac;border-radius:9px;
                        padding:0.7rem 1rem;font-size:0.85rem;">
              <span style="color:#16a34a;font-weight:700;">✓ Model Ready</span><br>
              <span style="color:#4b5563;">Checkpoint loaded</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#fef2f2;border:1px solid #fca5a5;border-radius:9px;
                        padding:0.7rem 1rem;font-size:0.85rem;">
              <span style="color:#dc2626;font-weight:700;">⚠ No Model Found</span><br>
              <span style="color:#4b5563;">Train the model first</span>
            </div>""", unsafe_allow_html=True)

        st.markdown("<hr>", unsafe_allow_html=True)

        total, tumor, clear = get_audit_stats()
        st.markdown(f"""
        <div style="background:#ffffff;border:1px solid #e5e7eb;border-radius:10px;
                    padding:0.8rem 1rem;font-size:0.85rem;">
          <div style="font-weight:700;margin-bottom:0.5rem;color:#6b7280;
                      font-size:0.7rem;text-transform:uppercase;">
            Session Stats (Audit)
          </div>
          <div>📁 Total scans: <b>{total}</b></div>
          <div>⚠️ Tumors detected: <b style="color:#dc2626;">{tumor}</b></div>
          <div>✅ Clear scans: <b style="color:#16a34a;">{clear}</b></div>
        </div>
        """, unsafe_allow_html=True)

        return page.split("  ")[1].strip(), ckpt


# -----------------------------------------------------------------------------
# PAGE 1: Analyse MRI Scan
# -----------------------------------------------------------------------------
def page_analyse(ckpt):
    st.markdown("""
    <div style="background:#ffffff;border:1px solid #e5e7eb;border-radius:16px;
                padding:1.2rem 1.8rem;margin-bottom:1.5rem;">
      <div style="display:flex;align-items:center;gap:16px;">
        <div style="font-size:2.5rem;">🧠</div>
        <div>
          <div style="font-size:1.4rem;font-weight:800;color:#1f2937;">Brain MRI Analysis</div>
          <div style="font-size:0.9rem;color:#6b7280;">
            Upload scans · Get instant results with full explainability
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("⚙️  Prediction Settings", expanded=False):
        threshold = st.slider(
            "Confidence threshold for flagging",
            min_value=0.5, max_value=0.95, value=DEFAULT_THRESHOLD, step=0.05,
            help="Predictions below this confidence will be flagged for mandatory review."
        )
        enable_lime = st.checkbox("Generate LIME explanation", value=True,
                                  help="Highlights influential superpixels.")
        enable_shap = st.checkbox("Generate SHAP explanation", value=False,
                                  help="Pixel-level feature attribution (slower).")
        st.info("Batch processing: Upload multiple files. Same patient info applied to all.")

    col_left, col_right = st.columns([1, 1.1], gap="large")

    with col_left:
        st.markdown('<div class="med-card"><div class="med-card-title">📤 STEP 1 — Upload MRI Scan(s)</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Drag & drop or click to upload",
            type=["jpg", "jpeg", "png", "bmp", "dcm", "dicom"],
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="med-card"><div class="med-card-title">👤 STEP 2 — Patient Information</div>', unsafe_allow_html=True)
        p_name   = st.text_input("Patient Full Name", placeholder="e.g. Rahul Sharma")
        c1, c2   = st.columns(2)
        p_age    = c1.number_input("Age", min_value=1, max_value=120, value=35, step=1)
        p_gender = c2.selectbox("Gender", ["Male", "Female", "Other"])
        p_date   = st.date_input("Scan Date", value=date.today())
        p_notes  = st.text_area("Doctor Notes (optional)", height=80)
        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_files:
            analyse_clicked = st.button("🔬  Analyse All Scans", use_container_width=True)
        else:
            st.button("🔬  Analyse MRI Scan", use_container_width=True, disabled=True)
            analyse_clicked = False

    with col_right:
        if not uploaded_files:
            st.info("👆 Upload one or more MRI scans to begin.")
            return

        if not analyse_clicked:
            st.info("Click 'Analyse All Scans' to start.")
            return

        predictor, classes = load_predictor(threshold=threshold)

        batch_results = []
        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, uf in enumerate(uploaded_files):
            status_text.text(f"Processing {uf.name} ({i+1}/{len(uploaded_files)})")
            try:
                res = predictor.predict(uf, generate_gradcam=True)
                res['filename'] = uf.name
                res['flagged'] = res['confidence'] < (threshold * 100)
            except Exception as e:
                st.error(f"Error processing {uf.name}: {e}")
                continue

            if enable_lime:
                with st.spinner(f"Generating LIME for {uf.name}..."):
                    lime_fig = predictor.generate_lime(uf)
                    res['lime_fig'] = lime_fig
            if enable_shap:
                with st.spinner(f"Generating SHAP for {uf.name}..."):
                    shap_fig = predictor.generate_shap(uf)
                    res['shap_fig'] = shap_fig

            batch_results.append(res)
            progress_bar.progress((i+1)/len(uploaded_files))

        status_text.text("✅ Analysis complete!")
        st.session_state["last_batch_results"] = batch_results

        df = pd.DataFrame([{
            'File': r['filename'],
            'Prediction': r['predicted_class'],
            'Confidence': f"{r['confidence']:.1f}%",
            'Flagged': '⚠️ Yes' if r['flagged'] else '✓ No'
        } for r in batch_results])
        st.dataframe(df, use_container_width=True)

        for res in batch_results:
            with st.expander(f"📄 {res['filename']} – {res['predicted_class']} ({res['confidence']:.1f}%)"):
                display_single_result(res, threshold, enable_lime, enable_shap)

                col1, col2 = st.columns(2)
                with col1:
                    if st.button(f"💾 Save {res['filename']} to Records", key=f"save_{res['filename']}"):
                        img_b64 = pil_to_b64(res['original_image'])
                        meta = CLASS_META[res['predicted_class'].lower()]
                        save_scan(p_name, p_age, p_gender, p_date,
                                  meta["label"], res['predicted_class'], res['confidence'],
                                  meta["risk"], p_notes, img_b64)
                        log_prediction_to_audit(
                            {'name': p_name, 'age': p_age, 'gender': p_gender, 'notes': p_notes},
                            res, res['filename'], threshold
                        )
                        st.success("Saved to records and audit trail!")

                with col2:
                    pdf_bytes = generate_pdf_report(
                        patient_name=p_name, patient_age=p_age, patient_gender=p_gender,
                        scan_date=p_date,
                        result_label=CLASS_META[res['predicted_class'].lower()]['label'],
                        tumor_type=res['predicted_class'],
                        confidence=res['confidence'],
                        risk_level=CLASS_META[res['predicted_class'].lower()]['risk'],
                        explanation=CLASS_META[res['predicted_class'].lower()]['explanation'],
                        action=CLASS_META[res['predicted_class'].lower()]['action'],
                        doctor_notes=p_notes,
                        pil_img=res['original_image'],
                        overlay_img=res.get('gradcam_overlay'),
                        lime_fig=res.get('lime_fig'),
                        shap_fig=res.get('shap_fig'),
                        probs_dict=res['probabilities'],
                        flagged=res['flagged'],
                        threshold=threshold
                    )
                    st.download_button(
                        "📥 Download PDF Report",
                        pdf_bytes,
                        f"NeuroScan_{res['filename']}_{datetime.now():%Y%m%d}.pdf",
                        "application/pdf",
                        key=f"pdf_{res['filename']}"
                    )


def display_single_result(res, threshold, enable_lime, enable_shap):
    meta = CLASS_META[res['predicted_class'].lower()]
    is_tumor = res['predicted_class'].lower() != "notumor"
    box_class = "result-positive" if is_tumor else "result-negative"

    st.markdown(f"""
    <div class="{box_class}">
      <div class="result-title" style="color:{meta['color']};">{meta['icon']} {meta['label']}</div>
      <div class="result-sub">
        <span class="{meta['badge']}">{meta['risk']}</span> · Confidence: {res['confidence']:.1f}%
        { ' · <span style="color:#dc2626;font-weight:700;">⚠️ FLAGGED</span>' if res['flagged'] else '' }
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown(confidence_bar(res['confidence'], meta['color']), unsafe_allow_html=True)

    if res.get('gradcam_overlay') is not None:
        c1, c2 = st.columns(2)
        c1.image(res['original_image'], caption="Original", use_container_width=True)
        c2.image(res['gradcam_overlay'], caption="Grad-CAM Heatmap", use_container_width=True)

    with st.expander("📊  Probability Breakdown"):
        for cls, pct in sorted(res['probabilities'].items(), key=lambda x: x[1], reverse=True):
            cm = CLASS_META.get(cls.lower(), {})
            c = cm.get("color", "#2563eb")
            st.markdown(f"""
            <div style="margin-bottom:0.6rem;">
              <div style="display:flex;justify-content:space-between;font-size:0.9rem;font-weight:600;">
                <span>{cm.get('icon','⚪')} {cls.capitalize()}</span>
                <span style="color:{c};">{pct:.1f}%</span>
              </div>
              <div style="height:9px;background:#e5e7eb;border-radius:999px;">
                <div style="width:{pct}%;height:100%;background:{c};border-radius:999px;"></div>
              </div>
            </div>""", unsafe_allow_html=True)

    if enable_lime and 'lime_fig' in res and res['lime_fig'] is not None:
        st.markdown("#### LIME Explanation")
        st.pyplot(res['lime_fig'])

    if enable_shap and 'shap_fig' in res and res['shap_fig'] is not None:
        st.markdown("#### SHAP Attribution")
        st.pyplot(res['shap_fig'])

    st.markdown(f"""
    <div style="background:{'#fef2f2' if is_tumor else '#f0fdf4'};border-radius:10px;padding:0.9rem 1.2rem;margin-top:1rem;">
      <b style="font-size:0.95rem;">📋 Recommended Action:</b><br>
      <span style="color:{meta['color']};font-weight:600;">{meta['action']}</span>
    </div>
    """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# PAGE 2: Patient Records
# -----------------------------------------------------------------------------
def page_records():
    st.markdown("""
    <div style="background:#fff;border:1px solid #e5e7eb;border-radius:16px;
                padding:1.2rem 1.8rem;margin-bottom:1.5rem;">
      <div style="font-size:1.3rem;font-weight:800;color:#1f2937;">📋 Patient Records</div>
      <div style="font-size:0.9rem;color:#6b7280;">All saved MRI analyses</div>
    </div>""", unsafe_allow_html=True)

    scans = load_all_scans()
    if not scans:
        st.info("No records yet. Analyse and save scans to populate.")
        return

    search = st.text_input("🔍 Search by patient name")
    if search:
        scans = [s for s in scans if search.lower() in (s[1] or "").lower()]

    total = len(scans)
    tumor = sum(1 for s in scans if "No Tumor" not in s[6])
    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-chip"><div class="stat-val">{total}</div><div class="stat-name">Total</div></div>
      <div class="stat-chip" style="border-left:3px solid #dc2626;"><div class="stat-val" style="color:#dc2626;">{tumor}</div><div class="stat-name">Tumors</div></div>
      <div class="stat-chip" style="border-left:3px solid #16a34a;"><div class="stat-val" style="color:#16a34a;">{total-tumor}</div><div class="stat-name">Clear</div></div>
    </div>""", unsafe_allow_html=True)

    for s in scans:
        sid, name, age, gender, s_date, s_time, result, ttype, conf, risk = s
        meta = CLASS_META.get(ttype.lower(), CLASS_META["notumor"])
        with st.expander(f"{meta['icon']} {name or 'Unknown'} · {result} · {s_date}"):
            c1, c2 = st.columns([1, 2])
            with c1:
                row = load_scan_by_id(sid)
                if row and row[-1]:
                    try:
                        img = b64_to_pil(row[-1])
                        st.image(img, caption="MRI Scan", use_container_width=True)
                    except:
                        st.caption("Image unavailable")
            with c2:
                st.markdown(f"""
                **Patient:** {name or '—'} · Age: {age or '—'} · Gender: {gender or '—'}<br>
                **Scan Date:** {s_date} {s_time}<br>
                **Result:** <span style="color:{meta['color']};font-weight:700;">{result}</span><br>
                **Confidence:** {conf:.1f}% · <span class="{meta['badge']}">{risk}</span>
                """, unsafe_allow_html=True)
                if row and row[10]:
                    st.caption(f"Doctor Notes: {row[10]}")

            if st.button("🗑️ Delete", key=f"del_{sid}"):
                delete_scan(sid)
                st.success("Deleted.")
                st.rerun()


# -----------------------------------------------------------------------------
# PAGE 3: Reports & History
# -----------------------------------------------------------------------------
def page_reports():
    st.markdown("""
    <div style="background:#fff;border:1px solid #e5e7eb;border-radius:16px;
                padding:1.2rem 1.8rem;margin-bottom:1.5rem;">
      <div style="font-size:1.3rem;font-weight:800;color:#1f2937;">📊 Reports & Performance</div>
      <div style="font-size:0.9rem;color:#6b7280;">Model metrics, audit trail, analytics</div>
    </div>""", unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Training History", "🎯 Model Performance",
        "🗂️ Scan Analytics", "📋 Audit Trail"
    ])

    with tab1:
        hist_path = os.path.join(SAVED_MODELS_DIR, "history.json")
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                hist = json.load(f)
            epochs = list(range(1, len(hist["train_loss"])+1))

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            ax1.plot(epochs, hist["train_loss"], label="Train", marker="o")
            ax1.plot(epochs, hist["val_loss"], label="Validation", marker="s")
            ax1.set_title("Loss"); ax1.legend(); ax1.grid(alpha=0.3)

            ax2.plot(epochs, hist["train_acc"], label="Train", marker="o")
            ax2.plot(epochs, hist["val_acc"], label="Validation", marker="s")
            ax2.set_title("Accuracy (%)"); ax2.legend(); ax2.grid(alpha=0.3)
            st.pyplot(fig)
            st.success(f"Best Val Accuracy: {max(hist['val_acc']):.2f}%")
        else:
            st.info("No training history found.")

    with tab2:
        if st.button("Calculate Performance on Test Set"):
            with st.spinner("Evaluating model on test set..."):
                from src.dataset import get_dataloaders
                from src.dashboard import compute_metrics, plot_roc_curves, plot_metrics_table

                predictor, classes = load_predictor()
                data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
                _, _, test_loader, _ = get_dataloaders(
                    data_dir=data_dir, batch_size=32, img_size=IMG_SIZE, num_workers=0
                )
                metrics = compute_metrics(predictor.model, test_loader, predictor.device, classes)

                st.plotly_chart(plot_roc_curves(metrics, classes), use_container_width=True)
                st.plotly_chart(plot_metrics_table(metrics, classes), use_container_width=True)

                from src.utils import plot_confusion_matrix
                fig_cm = plot_confusion_matrix(metrics['confusion_matrix'], classes, normalize=False, return_fig=True)
                st.pyplot(fig_cm)

    with tab3:
        audit_df = get_audit_log()
        if not audit_df.empty:
            class_counts = audit_df['predicted_class'].value_counts().reset_index()
            class_counts.columns = ['Class', 'Count']
            fig = px.pie(class_counts, values='Count', names='Class', title='Prediction Distribution')
            st.plotly_chart(fig)

            fig2 = px.histogram(audit_df, x='confidence', nbins=20, title='Confidence Distribution')
            st.plotly_chart(fig2)
        else:
            st.info("No predictions logged yet.")

    with tab4:
        audit_df = get_audit_log()
        if not audit_df.empty:
            st.dataframe(audit_df[['timestamp', 'patient_name', 'image_filename', 'predicted_class', 'confidence', 'flagged']])
            csv = audit_df.to_csv(index=False).encode()
            st.download_button("⬇️ Download Audit Log (CSV)", csv, "audit_log.csv", "text/csv")
        else:
            st.info("Audit trail empty.")


# -----------------------------------------------------------------------------
# PAGE 4: How To Use
# -----------------------------------------------------------------------------
def page_howto():
    st.markdown("""
    <div style="background:#fff;border:1px solid #e5e7eb;border-radius:16px;padding:1.5rem;">
      <div style="font-size:1.4rem;font-weight:800;">ℹ️ How To Use</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("""
    **1. Upload MRI Scans** – Supports JPG, PNG, BMP, DICOM (.dcm). Multiple files allowed.  
    **2. Enter Patient Info** – Name, age, gender, scan date, notes.  
    **3. Click Analyse** – Get prediction, Grad‑CAM, LIME, SHAP (optional).  
    **4. Review & Save** – Flagged cases (< threshold) are highlighted. Download PDF report or save to records.  
    **5. Dashboard** – Monitor model performance and audit trail.
    """)
    st.markdown('<div class="disclaimer">⚠️ AI is an aid, not a replacement for clinical judgment.</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    page, ckpt = render_sidebar()
    if page == "Analyse MRI Scan":
        page_analyse(ckpt)
    elif page == "Patient Records":
        page_records()
    elif page == "Reports & History":
        page_reports()
    elif page == "How To Use":
        page_howto()


if __name__ == "__main__":
    main()