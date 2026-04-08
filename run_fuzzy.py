"""Run only the Mamdani Fuzzy Inference System."""
import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from setup_project import setup
from features.extract_features import extract_dataset_features
from models.fuzzy_classifier import create_fuzzy_classifier
from evaluation.compare import compute_metrics
from evaluation.visualize import plot_confusion_matrix


def main():
    print("=" * 50)
    print("  Mamdani Fuzzy Inference System")
    print("=" * 50)

    setup()
    X_train, X_test, y_train, y_test, scaler, pca, label_map = (
        extract_dataset_features()
    )
    n_classes = len(label_map)

    print("\nTraining Mamdani FIS...")
    clf = create_fuzzy_classifier(n_top_features=5, n_rules=10)
    t0 = time.time()
    clf.fit(X_train, y_train, n_classes)
    train_time = time.time() - t0

    print("Running predictions...")
    t0 = time.time()
    preds = clf.predict(X_test)
    inf_time = time.time() - t0

    metrics = compute_metrics(y_test, preds, train_time, inf_time, "Mamdani FIS")
    print(f"\nAccuracy: {metrics['accuracy']:.4f}")
    print(f"F1-Score: {metrics['f1_macro']:.4f}")
    print(f"Train time: {train_time:.2f}s | Inference: {inf_time:.2f}s")
    print("\n" + metrics["classification_report"])
    plot_confusion_matrix(metrics["confusion_matrix"], "Mamdani FIS")


if __name__ == "__main__":
    main()
