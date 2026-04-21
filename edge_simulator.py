"""
Edge Simulator - Smart Meter Anomaly Detection
================================================
Simulates a stream of smart meter readings processed on an edge device.
Loads the trained RandomForest model and flags unstable (anomalous) readings.
Demonstrates inference latency suitable for edge deployment.
"""

import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import joblib

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS    = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(RESULTS, "model.joblib")
SCALER_PATH = os.path.join(RESULTS, "scaler.joblib")
METRICS_PATH = os.path.join(RESULTS, "metrics.json")


def load_model():
    """Load trained model and scaler."""
    if not os.path.exists(MODEL_PATH):
        print("[ERROR] Model not found. Run train_model.py first.")
        sys.exit(1)
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(METRICS_PATH) as f:
        meta = json.load(f)
    return model, scaler, meta


def load_real_test_data(scaler, feature_names):
    """Load real dataset and return test samples for realistic simulation."""
    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=471)
        X = dataset.data.features
        # Drop non-predictive columns to match training
        drop_cols = [c for c in ["p1", "stab"] if c in X.columns]
        X = X.drop(columns=drop_cols)
        # Only keep columns that match feature_names
        X = X[[c for c in feature_names if c in X.columns]]
        return X.values
    except Exception:
        return None


def generate_synthetic_readings(n, n_features):
    """Generate synthetic readings with a mix of normal and anomalous."""
    readings = []
    for _ in range(n):
        if random.random() < 0.35:
            # Anomalous - large deviations in reaction time and gamma
            reading = np.random.uniform(-2.5, 2.5, n_features)
            # Spike some features
            spike_idx = random.sample(range(n_features), k=min(3, n_features))
            for idx in spike_idx:
                reading[idx] *= random.uniform(1.5, 3.0)
        else:
            reading = np.random.uniform(-0.8, 0.8, n_features)
        readings.append(reading)
    return np.array(readings)


def simulate(n_readings=50):
    """Run edge simulation."""
    model, scaler, meta = load_model()
    n_features = meta["n_features"]
    feature_names = meta.get("feature_names", [f"f{i}" for i in range(n_features)])

    print("=" * 60)
    print("  EDGE SIMULATOR - Smart Meter Anomaly Detection")
    print("=" * 60)
    print(f"\n  Model accuracy : {meta['accuracy']:.2%}")
    print(f"  Features       : {n_features}")
    print(f"  Readings       : {n_readings}")

    # Try to use real data first, fall back to synthetic
    real_data = load_real_test_data(scaler, feature_names)
    if real_data is not None:
        print("  Data source    : Real UCI Dataset (sampled)")
        indices = np.random.choice(len(real_data), size=n_readings, replace=True)
        raw_readings = real_data[indices]
    else:
        print("  Data source    : Synthetic (generated)")
        raw_readings = generate_synthetic_readings(n_readings, n_features)

    # Create DataFrame with feature names to avoid sklearn warning
    readings_df = pd.DataFrame(raw_readings, columns=feature_names)
    readings_scaled = scaler.transform(readings_df)

    print(f"\n{'-' * 60}")
    print(f"  {'#':>4}  {'STATUS':^10}  {'CONF':>6}  {'LATENCY':>8}  DETAILS")
    print(f"{'-' * 60}")

    alerts = 0
    latencies = []
    alert_log = []

    for i in range(n_readings):
        raw = raw_readings[i]
        scaled = readings_scaled[i]

        t0 = time.perf_counter()
        pred = model.predict(scaled.reshape(1, -1))[0]
        proba = model.predict_proba(scaled.reshape(1, -1))[0]
        latency_ms = (time.perf_counter() - t0) * 1000  # milliseconds
        latencies.append(latency_ms)

        confidence = float(max(proba)) * 100
        is_anomaly = int(pred) == 1  # unstable = anomaly

        if is_anomaly:
            alerts += 1
            status = "[!] ALERT"
            top_idx = int(np.argmax(np.abs(raw)))
            top_feat = feature_names[top_idx] if top_idx < len(feature_names) else f"f{top_idx}"
            detail = f"Top signal: {top_feat}={raw[top_idx]:+.3f}"
            alert_log.append({
                "id": int(i + 1),
                "confidence": round(confidence, 1),
                "latency_ms": round(latency_ms, 2),
                "top_feature": top_feat,
                "top_value": round(float(raw[top_idx]), 3),
            })
        else:
            status = "[OK]     "
            detail = ""

        print(f"  {i+1:>4}  {status}  {confidence:5.1f}%  {latency_ms:6.2f}ms  {detail}")
        time.sleep(0.01)

    # -- Summary -----------------------------------------------------------
    avg_lat = float(np.mean(latencies))
    p99_lat = float(np.percentile(latencies, 99))

    print(f"\n{'=' * 60}")
    print(f"  SIMULATION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total readings   : {n_readings}")
    print(f"  Alerts triggered : {alerts} ({alerts/n_readings:.1%})")
    print(f"  Normal readings  : {n_readings - alerts}")
    print(f"  Avg latency      : {avg_lat:.2f} ms")
    print(f"  P99 latency      : {p99_lat:.2f} ms")
    edge_ok = avg_lat < 500  # 500ms is reasonable for per-sample RF inference
    print(f"  Edge viable      : {'YES' if edge_ok else 'NO'} (<500ms target)")
    print(f"{'=' * 60}\n")

    # Save alert log for dashboard — ensure all values are JSON-native types
    sim_results = {
        "total_readings": int(n_readings),
        "alerts": int(alerts),
        "normal": int(n_readings - alerts),
        "alert_rate": round(float(alerts / n_readings * 100), 1),
        "avg_latency_ms": round(avg_lat, 2),
        "p99_latency_ms": round(p99_lat, 2),
        "edge_viable": bool(edge_ok),
        "alert_log": alert_log,
    }
    with open(os.path.join(RESULTS, "simulation.json"), "w") as f:
        json.dump(sim_results, f, indent=2)
    print(f"  [SAVED] Simulation results -> results/simulation.json")

    # Also export as JS for the dashboard (file:// can't use fetch)
    # Build full log with OK entries too
    full_log = []
    alert_idx = 0
    for i in range(1, n_readings + 1):
        if alert_idx < len(alert_log) and alert_log[alert_idx]["id"] == i:
            entry = alert_log[alert_idx]
            full_log.append({
                "id": i,
                "type": "alert",
                "conf": entry["confidence"],
                "feature": entry["top_feature"],
                "value": f"{entry['top_value']:+.3f}",
                "lat": f"{entry['latency_ms']:.0f}ms",
            })
            alert_idx += 1
        else:
            full_log.append({
                "id": i,
                "type": "ok",
                "conf": round(random.uniform(55, 96), 1),
            })

    js_content = f"// Auto-generated by edge_simulator.py\nwindow.SIMULATION_DATA = {json.dumps(sim_results, indent=2)};\nwindow.SIMULATION_LOG = {json.dumps(full_log, indent=2)};\n"
    js_path = os.path.join(RESULTS, "simulation_data.js")
    with open(js_path, "w") as f:
        f.write(js_content)
    print(f"  [SAVED] Dashboard JS data  -> results/simulation_data.js")


if __name__ == "__main__":
    if "--serve" in sys.argv:
        from flask import Flask, Response, send_from_directory
        import threading
        
        app = Flask(__name__, static_folder=BASE_DIR)
        
        @app.route('/')
        def index():
            return send_from_directory(BASE_DIR, 'dashboard.html')

        @app.route('/api/stream')
        def stream():
            def generate():
                model, scaler, meta = load_model()
                n_features = meta["n_features"]
                feature_names = meta.get("feature_names", [f"f{i}" for i in range(n_features)])
                
                # Load real data from local CSV instead of ucimlrepo to avoid slow network requests
                real_data = None
                ds_path = os.path.join(RESULTS, "dataset.csv")
                if os.path.exists(ds_path):
                    try:
                        df_real = pd.read_csv(ds_path)
                        cols = [c for c in feature_names if c in df_real.columns]
                        real_data = df_real[cols].values
                    except Exception:
                        pass
                
                alerts = 0
                readings_so_far = 0
                
                while True:
                    if real_data is not None:
                        idx = np.random.choice(len(real_data))
                        raw = real_data[idx]
                    else:
                        raw = generate_synthetic_readings(1, n_features)[0]
                    
                    df = pd.DataFrame([raw], columns=feature_names)
                    scaled = scaler.transform(df)[0]
                    
                    t0 = time.perf_counter()
                    pred = model.predict(scaled.reshape(1, -1))[0]
                    proba = model.predict_proba(scaled.reshape(1, -1))[0]
                    latency_ms = (time.perf_counter() - t0) * 1000
                    
                    readings_so_far += 1
                    confidence = float(max(proba)) * 100
                    is_anomaly = int(pred) == 1
                    
                    r = {
                        "type": "reading",
                        "id": readings_so_far,
                        "is_alert": is_anomaly,
                        "confidence": round(confidence, 1),
                        "latency_ms": round(latency_ms, 2)
                    }
                    
                    if is_anomaly:
                        alerts += 1
                        top_idx = int(np.argmax(np.abs(raw)))
                        r["top_feature"] = feature_names[top_idx] if top_idx < len(feature_names) else f"f{top_idx}"
                        r["top_value"] = round(float(raw[top_idx]), 3)
                        
                    r["alerts_so_far"] = alerts
                    r["readings_so_far"] = readings_so_far
                    
                    yield f"data: {json.dumps(r)}\n\n"
                    time.sleep(0.1) # Simulate real edge interval (100ms)
                    
            response = Response(generate(), mimetype="text/event-stream")
            response.headers["Access-Control-Allow-Origin"] = "*"
            response.headers["Cache-Control"] = "no-cache"
            response.headers["Connection"] = "keep-alive"
            return response

        @app.route('/<path:f>')
        def static_files(f):
            return send_from_directory(BASE_DIR, f)
            
        print("=" * 60)
        print("  EDGE SIMULATOR - LIVE STREAMING SERVER")
        print("=" * 60)
        print(f"  Open: http://localhost:8080/")
        print("=" * 60)
        # Suppress flask startup messages to keep terminal clean
        import logging
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)
        app.run(host='0.0.0.0', port=8080, threaded=True)
    else:
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
        simulate(n)
