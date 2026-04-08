"""Generate comparison data JSON from trained models for the web UI."""
import sys
import os
import json
import time
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR, SHORT_NAMES
from features.extract_features import extract_dataset_features
from models.anfis_model import ANFISModel
from evaluation.compare import compute_metrics
import tensorflow as tf
from sklearn.model_selection import train_test_split


def main():
    print("Generating comparison data...")

    # Load features
    X_train, X_test, y_train, y_test, scaler, pca, label_map = (
        extract_dataset_features()
    )
    n_classes = len(label_map)
    inv_label_map = {v: k for k, v in label_map.items()}

    # Load Fuzzy model
    with open(os.path.join(OUTPUT_DIR, "fuzzy_model.pkl"), "rb") as f:
        fuzzy_model = pickle.load(f)

    # Load ANFIS model
    anfis_model = tf.keras.models.load_model(
        os.path.join(OUTPUT_DIR, "anfis_model.keras"),
        custom_objects={"ANFISModel": ANFISModel},
    )

    # Fuzzy predictions
    print("  Running Mamdani FIS predictions...")
    t0 = time.time()
    fuzzy_preds = fuzzy_model.predict(X_test)
    fuzzy_inf_time = time.time() - t0

    # ANFIS predictions
    print("  Running ANFIS predictions...")
    t0 = time.time()
    anfis_probs = anfis_model.predict(X_test.astype(np.float32), verbose=0)
    anfis_preds = np.argmax(anfis_probs, axis=1)
    anfis_inf_time = time.time() - t0

    # Compute metrics
    m_fuzzy = compute_metrics(y_test, fuzzy_preds, 0.45, fuzzy_inf_time, "Mamdani FIS")
    m_anfis = compute_metrics(y_test, anfis_preds, 1.97, anfis_inf_time, "ANFIS")

    # Build JSON-serializable comparison
    class_names = SHORT_NAMES[:n_classes]
    comparison = {
        "summary": {
            "fuzzy": {
                "accuracy": round(m_fuzzy["accuracy"], 4),
                "precision": round(m_fuzzy["precision_macro"], 4),
                "recall": round(m_fuzzy["recall_macro"], 4),
                "f1": round(m_fuzzy["f1_macro"], 4),
                "train_time": round(m_fuzzy["train_time"], 2),
                "inference_time": round(m_fuzzy["inference_time"], 2),
            },
            "anfis": {
                "accuracy": round(m_anfis["accuracy"], 4),
                "precision": round(m_anfis["precision_macro"], 4),
                "recall": round(m_anfis["recall_macro"], 4),
                "f1": round(m_anfis["f1_macro"], 4),
                "train_time": round(m_anfis["train_time"], 2),
                "inference_time": round(m_anfis["inference_time"], 2),
            },
        },
        "per_class": {
            "classes": class_names,
            "fuzzy_f1": [round(v, 4) for v in m_fuzzy["f1_per_class"].tolist()],
            "anfis_f1": [round(v, 4) for v in m_anfis["f1_per_class"].tolist()],
            "fuzzy_precision": [round(v, 4) for v in m_fuzzy["precision_per_class"].tolist()],
            "anfis_precision": [round(v, 4) for v in m_anfis["precision_per_class"].tolist()],
            "fuzzy_recall": [round(v, 4) for v in m_fuzzy["recall_per_class"].tolist()],
            "anfis_recall": [round(v, 4) for v in m_anfis["recall_per_class"].tolist()],
        },
        "confusion_matrix": {
            "classes": class_names,
            "fuzzy": m_fuzzy["confusion_matrix"].tolist(),
            "anfis": m_anfis["confusion_matrix"].tolist(),
        },
        "plots": [
            "metrics_comparison.png",
            "per_class_f1.png",
            "time_comparison.png",
            "confusion_matrix_mamdani_fis.png",
            "confusion_matrix_anfis.png",
        ],
    }

    out_path = os.path.join(OUTPUT_DIR, "comparison_data.json")
    with open(out_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"  Saved: {out_path}")
    print("Done!")


if __name__ == "__main__":
    main()
