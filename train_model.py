"""
GridSense Edge - Smart Grid Stability Monitor - Model Training Pipeline
================================================================
Downloads the Smart Grid Stability dataset from UCI, trains a
RandomForestClassifier, evaluates performance, and exports all
artifacts (model, scaler, plots, metrics) for the dashboard.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)
import joblib

warnings.filterwarnings("ignore")

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# -- Paths -----------------------------------------------------------------
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS    = os.path.join(BASE_DIR, "results")
MODEL_PATH = os.path.join(RESULTS, "model.joblib")
SCALER_PATH = os.path.join(RESULTS, "scaler.joblib")
METRICS_PATH = os.path.join(RESULTS, "metrics.json")
os.makedirs(RESULTS, exist_ok=True)

# -- Plot style ------------------------------------------------------------
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#0f1117",
    "axes.edgecolor":   "#3a3f4b",
    "axes.labelcolor":  "#e0e0e0",
    "text.color":       "#e0e0e0",
    "xtick.color":      "#e0e0e0",
    "ytick.color":      "#e0e0e0",
    "grid.color":       "#2a2f3a",
    "font.family":      "sans-serif",
    "font.size":        11,
})


# ==========================================================================
#  1. LOAD DATASET
# ==========================================================================
def load_data():
    """Download the Electrical Grid Stability dataset from UCI, cache locally."""
    print("=" * 60)
    print("  GRIDSENSE EDGE - SMART GRID STABILITY MONITOR")
    print("=" * 60)

    cache_path = os.path.join(RESULTS, "dataset.csv")

    # Try local cache first
    if os.path.exists(cache_path):
        print("\n[*] Loading dataset from local cache ...")
        df = pd.read_csv(cache_path)
        print(f"   [OK] Loaded {len(df):,} samples from cache\n")
        return df

    print("\n[*] Downloading Smart Grid Stability dataset (first time only) ...")

    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=471)
        X = dataset.data.features
        y = dataset.data.targets
        if "stabf" in y.columns:
            y = y["stabf"]
        elif "stab" in y.columns:
            y = (y["stab"] > 0).astype(int)
            y = y.map({0: "stable", 1: "unstable"}) if hasattr(y, "map") else y
        else:
            y = y.iloc[:, -1]
        df = pd.concat([X, y.rename("stabf")], axis=1)
    except Exception as e:
        print(f"   [!] ucimlrepo failed ({e}), trying direct CSV download ...")
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00471/Data_for_UCI_named.csv"
        df = pd.read_csv(url)

    # Save to cache
    df.to_csv(cache_path, index=False)
    print(f"   [OK] Loaded {len(df):,} samples, cached to results/dataset.csv\n")
    return df


# ==========================================================================
#  2. EXPLORATORY DATA ANALYSIS
# ==========================================================================
def eda(df):
    """Print key stats about the dataset."""
    print("[*] Dataset Overview")
    print(f"   Shape      : {df.shape}")
    print(f"   Features   : {list(df.columns[:-1])}")
    print(f"   Target     : {df.columns[-1]}")
    print(f"   Null values: {df.isnull().sum().sum()}")
    print()

    target_col = df.columns[-1]
    print("[*] Class Distribution")
    dist = df[target_col].value_counts()
    for cls, count in dist.items():
        pct = count / len(df) * 100
        bar = "#" * int(pct / 2)
        print(f"   {cls:>10s}  {count:>5,}  ({pct:.1f}%)  {bar}")
    print()
    return target_col


# ==========================================================================
#  3. PREPROCESSING
# ==========================================================================
def preprocess(df, target_col):
    """Encode, scale, and split."""
    le = LabelEncoder()
    y = le.fit_transform(df[target_col])  # stable=0, unstable=1
    X = df.drop(columns=[target_col])

    # Drop non-predictive column if present
    if "p1" in X.columns:
        X = X.drop(columns=["p1"])

    # Also drop continuous stability if present alongside categorical
    if "stab" in X.columns:
        X = X.drop(columns=["stab"])

    feature_names = list(X.columns)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[*] Preprocessing")
    print(f"   Features used : {len(feature_names)}")
    print(f"   Train samples : {len(X_train):,}")
    print(f"   Test samples  : {len(X_test):,}")
    print()

    return X_train, X_test, y_train, y_test, scaler, le, feature_names


# ==========================================================================
#  4. TRAINING
# ==========================================================================
def train(X_train, y_train):
    """Train a Random Forest with tuned hyperparameters."""
    print("[*] Training Random Forest ...")
    t0 = time.time()
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"   [OK] Trained in {elapsed:.2f}s")
    print()
    return model


# ==========================================================================
#  5. EVALUATION & PLOTS
# ==========================================================================
def evaluate(model, X_test, y_test, le, feature_names):
    """Compute metrics, generate plots, save everything."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc   = accuracy_score(y_test, y_pred)
    prec  = precision_score(y_test, y_pred)
    rec   = recall_score(y_test, y_pred)
    f1    = f1_score(y_test, y_pred)
    auc   = roc_auc_score(y_test, y_proba)

    print("[*] Classification Report")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print(f"   Accuracy  : {acc:.4f}")
    print(f"   Precision : {prec:.4f}")
    print(f"   Recall    : {rec:.4f}")
    print(f"   F1 Score  : {f1:.4f}")
    print(f"   ROC-AUC   : {auc:.4f}")
    print()

    metrics = {
        "accuracy":  round(acc,  4),
        "precision": round(prec, 4),
        "recall":    round(rec,  4),
        "f1_score":  round(f1,   4),
        "roc_auc":   round(auc,  4),
        "n_train":   int(len(y_test) * 4),
        "n_test":    int(len(y_test)),
        "n_features": len(feature_names),
        "feature_names": feature_names,
    }

    # -- Confusion Matrix --------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="RdPu",
        xticklabels=le.classes_, yticklabels=le.classes_,
        linewidths=0.5, linecolor="#2a2f3a", ax=ax,
        annot_kws={"size": 16, "weight": "bold"},
    )
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Actual", fontsize=13)
    ax.set_title("Confusion Matrix", fontsize=15, fontweight="bold", pad=15)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "confusion_matrix.png"), dpi=150)
    plt.close(fig)
    print("   [SAVED] confusion_matrix.png")

    # -- Feature Importance ------------------------------------------------
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]
    top_n = min(12, len(feature_names))

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.cool(np.linspace(0.3, 0.9, top_n))
    bars = ax.barh(
        range(top_n),
        importances[idx[:top_n]][::-1],
        color=colors,
        edgecolor="#3a3f4b",
        height=0.7,
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in idx[:top_n]][::-1], fontsize=11)
    ax.set_xlabel("Importance", fontsize=13)
    ax.set_title("Feature Importance - Random Forest", fontsize=15, fontweight="bold", pad=15)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "feature_importance.png"), dpi=150)
    plt.close(fig)
    print("   [SAVED] feature_importance.png")

    # save top features to metrics
    metrics["top_features"] = [
        {"name": feature_names[i], "importance": round(float(importances[i]), 4)}
        for i in idx[:top_n]
    ]

    # -- ROC Curve ---------------------------------------------------------
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.fill_between(fpr, tpr, alpha=0.15, color="#8b5cf6")
    ax.plot(fpr, tpr, color="#8b5cf6", lw=2.5, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], ":", color="#555", lw=1)
    ax.set_xlabel("False Positive Rate", fontsize=13)
    ax.set_ylabel("True Positive Rate", fontsize=13)
    ax.set_title("ROC Curve", fontsize=15, fontweight="bold", pad=15)
    ax.legend(fontsize=12, loc="lower right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "roc_curve.png"), dpi=150)
    plt.close(fig)
    print("   [SAVED] roc_curve.png")

    return metrics


# ==========================================================================
#  6. SAVE ARTIFACTS
# ==========================================================================
def save_artifacts(model, scaler, metrics):
    """Persist model, scaler, and metrics."""
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n   [SAVED] Model  -> {MODEL_PATH}")
    print(f"   [SAVED] Scaler -> {SCALER_PATH}")
    print(f"   [SAVED] Metrics -> {METRICS_PATH}")
    print()


# ==========================================================================
#  MAIN
# ==========================================================================
if __name__ == "__main__":
    t_start = time.time()

    df = load_data()
    target_col = eda(df)
    X_train, X_test, y_train, y_test, scaler, le, features = preprocess(df, target_col)
    model = train(X_train, y_train)
    metrics = evaluate(model, X_test, y_test, le, features)
    save_artifacts(model, scaler, metrics)

    total = time.time() - t_start
    print("=" * 60)
    print(f"  [DONE] Pipeline complete in {total:.1f}s")
    print("=" * 60)
