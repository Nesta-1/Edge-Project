# GridSense Edge

> **Real-time smart grid stability monitoring using machine learning on edge devices.**  
> Model runs locally on smart meters — only alerts are sent to the cloud.

---

## Overview

This project implements an anomaly detection system for smart grid stability using a **Random Forest classifier**. The model is designed for **edge deployment** — running inference directly on smart meters with sub-second latency.

| Metric | Value |
|--------|-------|
| **Accuracy** | 92.65% |
| **Precision** | 92.67% |
| **Recall** | 96.08% |
| **F1 Score** | 94.34% |
| **ROC-AUC** | 98.34% |
| **Avg Latency** | 172 ms/sample |

## Architecture

```
Smart Meter → RF Model (on-device) → Classify → Alert Only → Cloud
```

Raw data never leaves the device. Only anomaly alerts are transmitted, preserving privacy and reducing bandwidth.

## Dataset

- **Source**: [UCI ML Repository — Electrical Grid Stability](https://archive.ics.uci.edu/dataset/471/)
- **Samples**: 10,000
- **Features**: 11 predictive (tau1-4, p2-4, g1-4)
- **Target**: stable / unstable
- **Class Split**: 63.8% unstable, 36.2% stable

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (downloads dataset automatically)
python train_model.py

# 3. Run edge simulation
python edge_simulator.py

# 4. Open the dashboard
# Open dashboard.html in your browser
```

## Project Structure

```
edge-for-nesu/
├── train_model.py       # Training pipeline (EDA, preprocessing, RF training)
├── edge_simulator.py    # Edge inference simulation with alert logging
├── dashboard.html       # Polished web dashboard with results
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── results/
    ├── model.joblib          # Trained Random Forest model
    ├── scaler.joblib         # StandardScaler for inference
    ├── metrics.json          # All evaluation metrics
    ├── simulation.json       # Edge simulation results
    ├── confusion_matrix.png  # Confusion matrix visualization
    ├── feature_importance.png # Feature importance chart
    └── roc_curve.png         # ROC curve
```

## Tools & Technologies

- **Python 3.12**
- **scikit-learn** — Random Forest Classifier
- **pandas / numpy** — Data processing
- **matplotlib / seaborn** — Visualization
- **HTML/CSS/JS** — Dashboard

## License

Dataset licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).  
Citation: Arzamasov, V. (2018). Electrical Grid Stability Simulated Data. UCI ML Repository.
