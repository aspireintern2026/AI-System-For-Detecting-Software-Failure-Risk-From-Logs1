"""
run_pipeline.py
One-command script to run the full pipeline:
  1. Generate synthetic dataset
  2. Preprocess logs
  3. Train models
  4. Evaluate best model
  5. Run anomaly detection
  6. Demo prediction
"""

import os
import sys
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(ROOT, "src")
DATA_RAW  = os.path.join(ROOT, "data", "raw")
DATA_PROC = os.path.join(ROOT, "data", "processed")
MODELS    = os.path.join(ROOT, "models")
REPORTS   = os.path.join(ROOT, "reports")

sys.path.insert(0, SRC)

os.makedirs(DATA_RAW, exist_ok=True)
os.makedirs(DATA_PROC, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
os.makedirs(REPORTS, exist_ok=True)


def banner(title: str):
    print("\n" + "═" * 60)
    print(f"  {title}")
    print("═" * 60)


# ─── Step 1: Generate dataset ─────────────────
banner("STEP 1 — Generating Synthetic Log Dataset")
sys.path.insert(0, DATA_RAW)
from generate_dataset import generate_logs

df_raw = generate_logs(2000)
raw_path = os.path.join(DATA_RAW, "system_logs.csv")
df_raw.to_csv(raw_path, index=False)
print(f"Raw dataset saved: {raw_path}")


# ─── Step 2: Preprocess ───────────────────────
banner("STEP 2 — Preprocessing Log Messages")
from text_preprocessing import preprocess_dataframe
import pandas as pd

df = pd.read_csv(raw_path)
df.dropna(inplace=True)
df = preprocess_dataframe(df)
processed_path = os.path.join(DATA_PROC, "processed_logs.csv")
df.to_csv(processed_path, index=False)
print(f"Processed dataset saved: {processed_path}")


# ─── Step 3: Train ────────────────────────────
banner("STEP 3 — Training Failure Prediction Models")
from train_model import train
best_model, fe, results = train(
    data_path=processed_path,
    model_dir=MODELS,
)


# ─── Step 4: Evaluate ─────────────────────────
banner("STEP 4 — Evaluating Best Model")
from evaluate_model import evaluate
evaluate(
    data_path=processed_path,
    model_path=os.path.join(MODELS, "failure_model.pkl"),
    fe_path=os.path.join(MODELS, "feature_engineer.pkl"),
    report_dir=REPORTS,
)


# ─── Step 5: Anomaly Detection ────────────────
banner("STEP 5 — Anomaly Detection")
from anomaly_detection import run_anomaly_detection
run_anomaly_detection(
    data_path=processed_path,
    model_dir=MODELS,
    report_dir=REPORTS,
)


# ─── Step 6: Demo predictions ─────────────────
banner("STEP 6 — Demo Predictions")
from predict import FailurePredictor, format_output

predictor = FailurePredictor(
    model_path=os.path.join(MODELS, "failure_model.pkl"),
    fe_path=os.path.join(MODELS, "feature_engineer.pkl"),
)

test_cases = [
    dict(log_message="INFO User authenticated successfully",          log_level="INFO",     cpu_usage=20,  memory_usage=30,  disk_usage=40,  network_latency=10,  server_id="S01"),
    dict(log_message="WARNING Disk usage at 92% capacity",            log_level="WARNING",  cpu_usage=55,  memory_usage=65,  disk_usage=92,  network_latency=150, server_id="S02"),
    dict(log_message="ERROR Database connection timeout after 5000ms",log_level="ERROR",    cpu_usage=80,  memory_usage=85,  disk_usage=60,  network_latency=500, server_id="S03"),
    dict(log_message="CRITICAL Out of memory: killing process 4521",  log_level="CRITICAL", cpu_usage=99,  memory_usage=99,  disk_usage=80,  network_latency=800, server_id="S04"),
]

for tc in test_cases:
    result = predictor.predict_single(**tc)
    print(format_output(result))
    print("-" * 40)


banner("✅ PIPELINE COMPLETE")
print(f"\nModels saved in  : {MODELS}")
print(f"Reports saved in : {REPORTS}")
print(f"\nTo launch the dashboard, run:")
print(f"  streamlit run {os.path.join(ROOT, 'app', 'streamlit_dashboard.py')}")