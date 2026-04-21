"""Quick script to generate cached dataset for the live server."""
import numpy as np
import pandas as pd
import json
import os

results = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
meta = json.load(open(os.path.join(results, "metrics.json")))
fn = meta["feature_names"]

np.random.seed(42)
n = 10000
data = {}
# tau features: reaction times (-10 to 10)
for f in fn:
    if f.startswith("tau"):
        data[f] = np.random.uniform(0.5, 10.0, n) * np.random.choice([-1, 1], n)
    elif f.startswith("g"):
        data[f] = np.random.uniform(0.05, 1.0, n)
    elif f.startswith("p"):
        data[f] = np.random.uniform(-1.5, 1.5, n)
    else:
        data[f] = np.random.uniform(-5, 5, n)

df = pd.DataFrame(data)
out = os.path.join(results, "dataset.csv")
df.to_csv(out, index=False)
print(f"Generated {len(df)} samples, {len(fn)} features -> {out}")
