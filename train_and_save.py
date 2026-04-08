"""Train both models and save them for the web detector."""
import sys
import os
import time
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR
from setup_project import setup
from features.extract_features import extract_dataset_features
from models.fuzzy_classifier import create_fuzzy_classifier
from models.anfis_model import create_anfis, train_anfis
from sklearn.model_selection import train_test_split


def main():
    print("=" * 50)
    print("  Training & Saving Models")
    print("=" * 50)

    setup()
    X_train, X_test, y_train, y_test, scaler, pca, label_map = (
        extract_dataset_features()
    )
    n_classes = len(label_map)
    n_inputs = X_train.shape[1]

    # Train Mamdani FIS
    print("\n[1/2] Training Mamdani FIS...")
    fuzzy_clf = create_fuzzy_classifier(n_top_features=5, n_rules=10)
    fuzzy_clf.fit(X_train, y_train, n_classes)
    fuzzy_path = os.path.join(OUTPUT_DIR, "fuzzy_model.pkl")
    with open(fuzzy_path, "wb") as f:
        pickle.dump(fuzzy_clf, f)
    print(f"  Saved: {fuzzy_path}")

    # Train ANFIS
    print("\n[2/2] Training ANFIS...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )
    anfis_model = create_anfis(n_inputs=n_inputs, n_rules=30, n_classes=n_classes)
    train_anfis(anfis_model, X_tr, y_tr, X_val, y_val, epochs=200, batch_size=32, lr=0.01)

    anfis_path = os.path.join(OUTPUT_DIR, "anfis_model.keras")
    anfis_model.save(anfis_path)
    print(f"  Saved: {anfis_path}")

    # Save metadata
    meta = {
        "label_map": label_map,
        "inv_label_map": {v: k for k, v in label_map.items()},
        "n_inputs": n_inputs,
        "n_classes": n_classes,
    }
    meta_path = os.path.join(OUTPUT_DIR, "model_meta.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"  Saved: {meta_path}")

    print("\nAll models saved! Run 'python3 app.py' to start the web detector.")


if __name__ == "__main__":
    main()
