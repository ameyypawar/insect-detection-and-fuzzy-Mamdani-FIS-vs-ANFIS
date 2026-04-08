"""Run only the ANFIS (Neuro-Fuzzy) model."""
import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from setup_project import setup
from features.extract_features import extract_dataset_features
from models.anfis_model import create_anfis, train_anfis
from evaluation.compare import compute_metrics
from evaluation.visualize import plot_confusion_matrix
from sklearn.model_selection import train_test_split


def main():
    print("=" * 50)
    print("  ANFIS (Adaptive Neuro-Fuzzy Inference System)")
    print("=" * 50)

    setup()
    X_train, X_test, y_train, y_test, scaler, pca, label_map = (
        extract_dataset_features()
    )
    n_classes = len(label_map)
    n_inputs = X_train.shape[1]

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    print("\nTraining ANFIS...")
    model = create_anfis(n_inputs=n_inputs, n_rules=30, n_classes=n_classes)
    t0 = time.time()
    train_anfis(model, X_tr, y_tr, X_val, y_val, epochs=200, batch_size=32, lr=0.01)
    train_time = time.time() - t0

    print("Running predictions...")
    t0 = time.time()
    probs = model.predict(X_test.astype(np.float32))
    preds = np.argmax(probs, axis=1)
    inf_time = time.time() - t0

    metrics = compute_metrics(y_test, preds, train_time, inf_time, "ANFIS")
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"F1-Score: {metrics['f1_macro']:.4f}")
    print(f"Train time: {train_time:.2f}s | Inference: {inf_time:.2f}s")
    print("\n" + metrics["classification_report"])
    plot_confusion_matrix(metrics["confusion_matrix"], "ANFIS")


if __name__ == "__main__":
    main()
