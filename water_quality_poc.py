"""
Water Filtration: Predictive Water Quality Model (Proof of Concept)
--------------------------------------------------------------------
A small, self-contained ML pipeline for the kind of problem a water
filtration project typically involves: predicting whether filtered
water meets a safety threshold from sensor readings (pH, turbidity,
total dissolved solids, chlorine, flow rate).

The scope of the actual project isn't specified in the job post, so
this is built around the most common shape of this problem (tabular
sensor data, a classification or regression target) rather than one
specific dataset. Swap in real sensor data and the target variable
your project actually needs, and the same pipeline applies.

Run:
    python water_quality_poc.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import matplotlib.pyplot as plt

np.random.seed(0)
N_SAMPLES = 2000


# ---------------------------------------------------------------------------
# 1. Synthetic sensor data, standing in for real filtration sensor logs.
#    Safety label is derived from realistic thresholds (WHO-style
#    drinking water guidelines) with noise added, so the relationship
#    isn't trivially linear.
# ---------------------------------------------------------------------------
def make_dataset(n=N_SAMPLES):
    ph = np.random.normal(7.2, 0.9, n)
    turbidity = np.abs(np.random.normal(2.5, 2.0, n))          # NTU
    tds = np.abs(np.random.normal(350, 150, n))                 # ppm
    chlorine = np.abs(np.random.normal(1.0, 0.6, n))            # mg/L
    flow_rate = np.abs(np.random.normal(15, 5, n))               # L/min

    # A water sample counts as "safe" if it falls inside typical
    # drinking-water bounds, with random noise so the boundary isn't clean.
    score = (
        ((ph > 6.5) & (ph < 8.5)).astype(float)
        + (turbidity < 4.0).astype(float)
        + (tds < 500).astype(float)
        + ((chlorine > 0.2) & (chlorine < 2.0)).astype(float)
    )
    noise = np.random.normal(0, 0.4, n)
    safe = ((score + noise) >= 3.0).astype(int)

    return pd.DataFrame({
        "ph": ph,
        "turbidity_ntu": turbidity,
        "tds_ppm": tds,
        "chlorine_mgL": chlorine,
        "flow_rate_Lmin": flow_rate,
        "safe": safe,
    })


# ---------------------------------------------------------------------------
# 2. Train a small classifier and evaluate it.
# ---------------------------------------------------------------------------
def train_and_evaluate(df):
    X = df.drop(columns=["safe"])
    y = df["safe"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=0)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"Test accuracy: {acc:.3f}")
    print(f"Test ROC AUC:  {auc:.3f}\n")
    print(classification_report(y_test, preds, target_names=["unsafe", "safe"]))

    return model, X_test, y_test, preds


def plot_feature_importance(model, feature_names, out_path="feature_importance.png"):
    importances = model.feature_importances_
    order = np.argsort(importances)

    plt.figure(figsize=(6, 4))
    plt.barh(np.array(feature_names)[order], importances[order])
    plt.xlabel("Importance")
    plt.title("Feature importance: predicting water safety")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"Saved feature importance plot to {out_path}")


def plot_confusion(y_test, preds, out_path="confusion_matrix.png"):
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, preds, display_labels=["unsafe", "safe"], ax=ax, colorbar=False
    )
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"Saved confusion matrix to {out_path}")


if __name__ == "__main__":
    df = make_dataset()
    print(f"Generated {len(df)} synthetic sensor readings")
    print(f"Class balance: {df['safe'].mean():.1%} labeled safe\n")

    model, X_test, y_test, preds = train_and_evaluate(df)
    plot_feature_importance(model, X_test.columns)
    plot_confusion(y_test, preds)
