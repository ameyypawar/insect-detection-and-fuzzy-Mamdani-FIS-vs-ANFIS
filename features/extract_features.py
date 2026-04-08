"""Feature extraction pipeline: load images, extract features, PCA, cache."""
import os
import numpy as np
import cv2
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import pickle

from config import (
    DATA_DIR, OUTPUT_DIR, FEATURE_CACHE, IMG_SIZE,
    RANDOM_SEED, TEST_SPLIT, N_PCA_COMPONENTS,
)
from features.feature_utils import extract_all_features


GIF_EXTENSIONS = {".gif"}
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def load_image(path):
    """Load an image, handling .gif via PIL and others via OpenCV."""
    ext = os.path.splitext(path)[1].lower()
    if ext in GIF_EXTENSIONS:
        pil_img = Image.open(path).convert("RGB")
        img = np.array(pil_img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, IMG_SIZE)
    return img


def extract_dataset_features(force=False):
    """Extract features from all images or load from cache.

    Returns: X_train, X_test, y_train, y_test, scaler, pca, label_map
    """
    cache_path = FEATURE_CACHE
    transformer_path = os.path.join(OUTPUT_DIR, "transformers.pkl")

    if not force and os.path.exists(cache_path) and os.path.exists(transformer_path):
        print("Loading features from cache...")
        data = np.load(cache_path)
        with open(transformer_path, "rb") as f:
            saved = pickle.load(f)
        return (
            data["X_train"], data["X_test"],
            data["y_train"], data["y_test"],
            saved["scaler"], saved["pca"], saved["label_map"],
        )

    print("Extracting features from images...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    classes = sorted(
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    label_map = {name: i for i, name in enumerate(classes)}

    X_raw = []
    y = []
    skipped = 0

    for class_name in classes:
        class_dir = os.path.join(DATA_DIR, class_name)
        files = os.listdir(class_dir)
        for fname in files:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VALID_EXTENSIONS:
                skipped += 1
                continue
            fpath = os.path.join(class_dir, fname)
            img = load_image(fpath)
            if img is None:
                skipped += 1
                continue
            features = extract_all_features(img)
            if np.any(np.isnan(features)) or np.any(np.isinf(features)):
                features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
            X_raw.append(features)
            y.append(label_map[class_name])
        print(f"  {class_name}: {len(files)} files processed")

    if skipped > 0:
        print(f"  Skipped {skipped} unreadable files")

    X_raw = np.array(X_raw)
    y = np.array(y)
    print(f"Feature matrix shape: {X_raw.shape}")

    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # PCA
    pca = PCA(n_components=N_PCA_COMPONENTS, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)
    explained = sum(pca.explained_variance_ratio_) * 100
    print(f"PCA: {N_PCA_COMPONENTS} components, {explained:.1f}% variance explained")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=TEST_SPLIT, random_state=RANDOM_SEED, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # Cache
    np.savez(
        cache_path,
        X_train=X_train, X_test=X_test,
        y_train=y_train, y_test=y_test,
    )
    with open(transformer_path, "wb") as f:
        pickle.dump({"scaler": scaler, "pca": pca, "label_map": label_map}, f)
    print("Features cached.")

    return X_train, X_test, y_train, y_test, scaler, pca, label_map
