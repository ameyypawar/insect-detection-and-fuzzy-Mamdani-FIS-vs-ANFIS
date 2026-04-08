"""Comparison engine for Fuzzy vs ANFIS models."""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)


def compute_metrics(y_true, y_pred, train_time, inference_time, model_name):
    """Compute all metrics for a model. Returns a dict."""
    return {
        "name": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_per_class": precision_score(y_true, y_pred, average=None, zero_division=0),
        "recall_per_class": recall_score(y_true, y_pred, average=None, zero_division=0),
        "f1_per_class": f1_score(y_true, y_pred, average=None, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
        "train_time": train_time,
        "inference_time": inference_time,
        "inference_per_sample": inference_time / max(len(y_true), 1),
    }


def print_comparison(metrics_fuzzy, metrics_anfis):
    """Print a formatted comparison table."""
    print("\n" + "=" * 70)
    print("          COMPARISON: Mamdani FIS vs ANFIS")
    print("=" * 70)
    header = f"{'Metric':<25} {'Mamdani FIS':>15} {'ANFIS':>15} {'Winner':>10}"
    print(header)
    print("-" * 70)

    rows = [
        ("Accuracy", "accuracy"),
        ("Precision (macro)", "precision_macro"),
        ("Recall (macro)", "recall_macro"),
        ("F1-Score (macro)", "f1_macro"),
    ]
    for label, key in rows:
        v1 = metrics_fuzzy[key]
        v2 = metrics_anfis[key]
        winner = "FIS" if v1 > v2 else ("ANFIS" if v2 > v1 else "Tie")
        print(f"{label:<25} {v1:>15.4f} {v2:>15.4f} {winner:>10}")

    print("-" * 70)
    t1 = metrics_fuzzy["train_time"]
    t2 = metrics_anfis["train_time"]
    winner = "FIS" if t1 < t2 else ("ANFIS" if t2 < t1 else "Tie")
    print(f"{'Training Time (s)':<25} {t1:>15.2f} {t2:>15.2f} {winner:>10}")

    t1 = metrics_fuzzy["inference_time"]
    t2 = metrics_anfis["inference_time"]
    winner = "FIS" if t1 < t2 else ("ANFIS" if t2 < t1 else "Tie")
    print(f"{'Inference Time (s)':<25} {t1:>15.2f} {t2:>15.2f} {winner:>10}")

    t1 = metrics_fuzzy["inference_per_sample"]
    t2 = metrics_anfis["inference_per_sample"]
    winner = "FIS" if t1 < t2 else ("ANFIS" if t2 < t1 else "Tie")
    print(f"{'Per-Sample Inf. (ms)':<25} {t1*1000:>15.2f} {t2*1000:>15.2f} {winner:>10}")
    print("=" * 70)

    print("\n--- Mamdani FIS Classification Report ---")
    print(metrics_fuzzy["classification_report"])
    print("\n--- ANFIS Classification Report ---")
    print(metrics_anfis["classification_report"])
