"""
Export Scikit-Learn Random Forest to ONNX for 100% Client-Side Inference

Usage:
    python export_onnx.py
"""

import os, json
import joblib
import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS  = os.path.join(BASE_DIR, "results")

print("[*] Loading model and scaler ...")
model = joblib.load(os.path.join(RESULTS, "model.joblib"))
scaler = joblib.load(os.path.join(RESULTS, "scaler.joblib"))
meta = json.load(open(os.path.join(RESULTS, "metrics.json")))

n_features = meta["n_features"]

print(f"[*] Converting Random Forest ({n_features} features) to ONNX ...")
# Define the input type
initial_type = [('float_input', FloatTensorType([None, n_features]))]

# Convert the scikit-learn model
onx = convert_sklearn(model, initial_types=initial_type, target_opset=12)

# Save the ONNX model
onnx_path = os.path.join(RESULTS, "rf_model.onnx")
with open(onnx_path, "wb") as f:
    f.write(onx.SerializeToString())

print(f"[OK] Model exported to: {onnx_path}")

# Also export scaler parameters so JS can scale incoming raw data
scaler_params = {
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "features": meta.get("feature_names", [])
}

with open(os.path.join(RESULTS, "scaler_params.json"), "w") as f:
    json.dump(scaler_params, f)

print("[OK] Scaler exported for JS.")
print("\n[!] You can now shut down the Python live_server.py!")
print("[!] Just open dashboard.html directly in the browser.")
