"""Main pipeline: Extract → Features → Fuzzy → ANFIS → Compare → Visualize."""
import sys
import os
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR
from setup_project import setup
from features.extract_features import extract_dataset_features
from models.fuzzy_classifier import create_fuzzy_classifier
from models.anfis_model import create_anfis, train_anfis
from evaluation.compare import compute_metrics, print_comparison
from evaluation.visualize import generate_all_plots


def main():
    print("=" * 60)
    print("  Farm Insect Classification: Fuzzy vs ANFIS")
    print("=" * 60)

    # Step 1: Setup dataset
    print("\n[Step 1/6] Setting up dataset...")
    if not setup():
        print("Dataset setup failed. Exiting.")
        return

    # Step 2: Extract features
    print("\n[Step 2/6] Extracting features...")
    X_train, X_test, y_train, y_test, scaler, pca, label_map = (
        extract_dataset_features()
    )
    n_classes = len(label_map)
    n_inputs = X_train.shape[1]
    print(f"  Classes: {n_classes}, Features: {n_inputs}")

    # Step 3: Train Mamdani FIS
    print("\n[Step 3/6] Training Mamdani Fuzzy Inference System...")
    fuzzy_clf = create_fuzzy_classifier(n_top_features=5, n_rules=10)
    t0 = time.time()
    fuzzy_clf.fit(X_train, y_train, n_classes)
    fuzzy_train_time = time.time() - t0
    print(f"  Training time: {fuzzy_train_time:.2f}s")

    print("  Running FIS predictions...")
    t0 = time.time()
    fuzzy_preds = fuzzy_clf.predict(X_test)
    fuzzy_inf_time = time.time() - t0
    print(f"  Inference time: {fuzzy_inf_time:.2f}s")

    # Step 4: Train ANFIS
    print("\n[Step 4/6] Training ANFIS (Neuro-Fuzzy)...")
    # Use a portion of training data as validation for ANFIS
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

    anfis_model = create_anfis(
        n_inputs=n_inputs, n_rules=30, n_classes=n_classes
    )
    t0 = time.time()
    train_anfis(
        anfis_model, X_tr, y_tr, X_val, y_val,
        epochs=200, batch_size=32, lr=0.01,
    )
    anfis_train_time = time.time() - t0
    print(f"  Training time: {anfis_train_time:.2f}s")

    print("  Running ANFIS predictions...")
    t0 = time.time()
    anfis_probs = anfis_model.predict(X_test.astype(np.float32))
    anfis_preds = np.argmax(anfis_probs, axis=1)
    anfis_inf_time = time.time() - t0
    print(f"  Inference time: {anfis_inf_time:.2f}s")

    # Step 5: Compare
    print("\n[Step 5/6] Computing comparison metrics...")
    metrics_fuzzy = compute_metrics(
        y_test, fuzzy_preds, fuzzy_train_time, fuzzy_inf_time, "Mamdani FIS"
    )
    metrics_anfis = compute_metrics(
        y_test, anfis_preds, anfis_train_time, anfis_inf_time, "ANFIS"
    )
    print_comparison(metrics_fuzzy, metrics_anfis)

    # Step 6: Visualize
    print("\n[Step 6/6] Generating visualizations...")
    generate_all_plots(metrics_fuzzy, metrics_anfis)

    print("\n" + "=" * 60)
    print("  Pipeline complete! Check outputs/ for all results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
