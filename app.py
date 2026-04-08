"""Web-based farm insect detector using Mamdani FIS and ANFIS."""
import sys
import os
import pickle
import json
import numpy as np
import cv2
from PIL import Image
from flask import Flask, render_template, request, jsonify, send_from_directory
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import OUTPUT_DIR, IMG_SIZE, SHORT_NAMES
from features.feature_utils import extract_all_features
from models.anfis_model import ANFISModel

app = Flask(__name__)

# Global model references
fuzzy_model = None
anfis_model = None
scaler = None
pca = None
inv_label_map = None
comparison_data = None


def load_models():
    """Load pre-trained models and transformers."""
    global fuzzy_model, anfis_model, scaler, pca, inv_label_map

    print("Loading models...")

    # Load transformers (scaler + PCA)
    with open(os.path.join(OUTPUT_DIR, "transformers.pkl"), "rb") as f:
        transformers = pickle.load(f)
    scaler = transformers["scaler"]
    pca = transformers["pca"]

    # Load metadata
    with open(os.path.join(OUTPUT_DIR, "model_meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    inv_label_map = meta["inv_label_map"]

    # Load Fuzzy model
    fuzzy_path = os.path.join(OUTPUT_DIR, "fuzzy_model.pkl")
    with open(fuzzy_path, "rb") as f:
        fuzzy_model = pickle.load(f)
    print("  Mamdani FIS loaded.")

    # Load ANFIS model
    anfis_path = os.path.join(OUTPUT_DIR, "anfis_model.keras")
    anfis_model = tf.keras.models.load_model(
        anfis_path, custom_objects={"ANFISModel": ANFISModel}
    )
    print("  ANFIS loaded.")

    # Load comparison results if available
    global comparison_data
    comp_path = os.path.join(OUTPUT_DIR, "comparison_data.json")
    if os.path.exists(comp_path):
        with open(comp_path, "r") as f:
            comparison_data = json.load(f)
        print("  Comparison data loaded.")
    else:
        print("  No comparison data found. Run 'python3 generate_comparison.py' to create it.")

    print("All models ready!")


def preprocess_image(image_bytes):
    """Read image bytes, extract features, apply scaler + PCA."""
    # Decode image
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        # Try PIL for formats cv2 can't handle
        from io import BytesIO
        pil_img = Image.open(BytesIO(image_bytes)).convert("RGB")
        img = np.array(pil_img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, IMG_SIZE)

    # Extract features
    features = extract_all_features(img)
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    # Transform
    features_scaled = scaler.transform(features.reshape(1, -1))
    features_pca = pca.transform(features_scaled)
    return features_pca


def get_fuzzy_scores(features_pca):
    """Get scores from all 15 Mamdani FIS classifiers."""
    x = features_pca[0]
    scores = []
    for c in sorted(fuzzy_model.classifiers.keys()):
        info = fuzzy_model.classifiers[c]
        if info is None:
            scores.append(0.0)
            continue
        # Use the appropriate evaluation method
        if hasattr(fuzzy_model, '_evaluate_single'):
            score = fuzzy_model._evaluate_single(x, info)
        else:
            # skfuzzy-based: evaluate via simulation
            try:
                sim = info["sim"]
                for j in range(fuzzy_model.n_top_features):
                    ant = info["antecedents"][j]
                    val = float(x[info["top_idx"][j]])
                    val = np.clip(val, ant.universe.min(), ant.universe.max())
                    sim.input[ant.label] = val
                sim.compute()
                score = list(sim.output.values())[0]
            except Exception:
                score = 0.0
        scores.append(score)

    scores = np.array(scores)
    # Normalize to probabilities
    total = scores.sum()
    if total > 0:
        probs = scores / total
    else:
        probs = np.ones(len(scores)) / len(scores)
    return probs


def get_top3(probs, model_name):
    """Return top-3 predictions as list of dicts."""
    top_idx = np.argsort(probs)[::-1][:3]
    results = []
    for idx in top_idx:
        results.append({
            "name": inv_label_map[idx],
            "confidence": float(probs[idx]),
        })
    return results


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"})

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"})

    try:
        image_bytes = file.read()
        features_pca = preprocess_image(image_bytes)

        # Mamdani FIS prediction
        fuzzy_probs = get_fuzzy_scores(features_pca)
        fuzzy_top3 = get_top3(fuzzy_probs, "Mamdani FIS")

        # ANFIS prediction
        anfis_probs = anfis_model.predict(features_pca.astype(np.float32), verbose=0)
        anfis_top3 = get_top3(anfis_probs[0], "ANFIS")

        return jsonify({
            "fuzzy": fuzzy_top3,
            "anfis": anfis_top3,
        })
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"})


@app.route("/comparison")
def comparison():
    """Return comparison metrics as JSON."""
    if comparison_data is None:
        return jsonify({"error": "No comparison data. Run 'python3 generate_comparison.py' first."})
    return jsonify(comparison_data)


@app.route("/outputs/<path:filename>")
def serve_plot(filename):
    """Serve plot images from outputs directory."""
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    load_models()
    print("\nStarting web server at http://127.0.0.1:5000")
    app.run(debug=False, host="127.0.0.1", port=5000)
