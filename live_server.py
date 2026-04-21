"""
Live Server - Edge Simulation Dashboard (Flask)
=================================================
Runs REAL machine learning inference on the backend instantly.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import joblib
from flask import Flask, jsonify, send_from_directory, request

if sys.platform == "win32":
    try: sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except: pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS  = os.path.join(BASE_DIR, "results")
PORT     = 8080

print("[*] Loading Real Model...")
MODEL  = joblib.load(os.path.join(RESULTS, "model.joblib"))
SCALER = joblib.load(os.path.join(RESULTS, "scaler.joblib"))
META   = json.load(open(os.path.join(RESULTS, "metrics.json")))

FEATURES = META.get("feature_names", [])
N_FEAT   = META["n_features"]

REAL_DATA = None
ds_path = os.path.join(RESULTS, "dataset.csv")
if os.path.exists(ds_path):
    df = pd.read_csv(ds_path)
    cols = [c for c in FEATURES if c in df.columns]
    REAL_DATA = df[cols].values
    print(f"[OK] {len(REAL_DATA)} real samples loaded for simulation.")

app = Flask(__name__)

@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'dashboard.html')

@app.route('/<path:f>')
def static_files(f):
    return send_from_directory(BASE_DIR, f)

@app.route('/api/simulate')
def simulate():
    n = 50
    t0_api = time.time()
    
    # 1. Get raw data
    if REAL_DATA is not None:
        idx = np.random.choice(len(REAL_DATA), size=n, replace=True)
        raw_all = REAL_DATA[idx]
    else:
        raw_all = np.random.uniform(-5, 5, (n, N_FEAT))

    # 2. Scale
    df = pd.DataFrame(raw_all, columns=FEATURES)
    scaled = SCALER.transform(df)
    
    # 3. REAL INFERENCE
    t0_inf = time.time()
    preds = MODEL.predict(scaled)
    probas = MODEL.predict_proba(scaled)
    inf_time_ms = (time.time() - t0_inf) * 1000

    # 4. Format Results
    readings = []
    alerts = 0
    sub_ms_latency = inf_time_ms / n  # avg latency per prediction

    for i in range(n):
        conf = float(max(probas[i])) * 100
        is_anom = int(preds[i]) == 1
        r = {"id": i+1, "is_alert": is_anom, "confidence": round(conf, 1), "latency_ms": round(sub_ms_latency, 2)}
        if is_anom:
            alerts += 1
            top = int(np.argmax(np.abs(raw_all[i])))
            r["top_feature"] = FEATURES[top] if top < len(FEATURES) else f"f{top}"
            r["top_value"] = round(float(raw_all[i][top]), 3)
        r["alerts_so_far"] = alerts
        readings.append(r)

    total_time_ms = (time.time() - t0_api) * 1000
    
    return jsonify({
        "accuracy": META["accuracy"],
        "readings": readings,
        "summary": {
            "total": n, "alerts": alerts,
            "rate": round(alerts/n*100, 1),
            "avg_latency": round(sub_ms_latency, 2),
            "total_api_ms": round(total_time_ms, 1)
        }
    })

if __name__ == "__main__":
    print("=" * 50)
    print("  LIVE EDGE SIMULATION DASHBOARD - REAL INFERENCE")
    print("=" * 50)
    print(f"\n  Open: http://localhost:{PORT}")
    print(f"  Press Ctrl+C to stop.\n")
    print("=" * 50 + "\n")
    app.run(host='0.0.0.0', port=PORT, debug=False, threaded=True)
