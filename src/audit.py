import sqlite3
import pandas as pd
from datetime import datetime

DB_PATH = "logs/audit.db"

def init_audit_db():
    conn = sqlite3.connect(DB_PATH)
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

def log_prediction(patient_info, result, image_filename, threshold):
    conn = sqlite3.connect(DB_PATH)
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
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM predictions ORDER BY timestamp DESC", conn)
    conn.close()
    return df

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    total = cur.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    tumor = cur.execute("SELECT COUNT(*) FROM predictions WHERE predicted_class != 'notumor'").fetchone()[0]
    conn.close()
    return total, tumor, total - tumor

def get_all_predictions():
    return get_audit_log()