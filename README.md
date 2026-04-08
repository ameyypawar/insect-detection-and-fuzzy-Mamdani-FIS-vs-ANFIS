# Farm Insect Detection — Mamdani FIS vs ANFIS

A classification system for **15 types of farm insects** using two fuzzy-based approaches:

- **Mamdani Fuzzy Inference System (FIS)** — Traditional rule-based fuzzy logic
- **ANFIS (Adaptive Neuro-Fuzzy Inference System)** — Hybrid neural network + fuzzy logic

Includes a **web-based detector UI** where you upload an insect photo and see predictions from both models side by side, plus a full **model comparison dashboard**.

## Dataset

- **Source**: Farm insects image dataset (1,591 images, 15 classes)
- **Classes**: Africanized Honey Bees, Aphids, Armyworms, Brown Marmorated Stink Bugs, Cabbage Loopers, Citrus Canker, Colorado Potato Beetles, Corn Borers, Corn Earworms, Fall Armyworms, Fruit Flies, Spider Mites, Thrips, Tomato Hornworms, Western Corn Rootworms

## How It Works

### Feature Extraction Pipeline
Images are converted to a **159-dimensional feature vector** using:
- **Color features** (114 dims): RGB/HSV histograms + statistical moments
- **Texture features** (36 dims): Local Binary Patterns (LBP) + GLCM properties
- **Shape features** (9 dims): Hu moments + edge density

Features are normalized with StandardScaler and reduced to **30 dimensions via PCA** (82.3% variance retained).

### Mamdani FIS
- One-vs-Rest architecture: 15 binary fuzzy classifiers
- Top 5 most discriminative features selected per class (ANOVA F-test)
- Triangular membership functions auto-generated from data percentiles
- Fuzzy rules generated via K-means clustering of positive samples

### ANFIS
- Custom 5-layer TensorFlow implementation
- Gaussian membership functions with trainable centers and widths
- TSK-type linear consequents with softmax output
- K-means initialization for stable training
- Log-space firing strengths for numerical stability

## Quick Start

### 1. Install Dependencies
```bash
pip3 install scikit-fuzzy scikit-image
```
Other requirements (TensorFlow, scikit-learn, OpenCV, Flask, matplotlib, seaborn) should be installed separately if not present.

### 2. Setup Dataset
Place `archive.zip` at `/Users/amey/Projects/clg/archive.zip`, then:
```bash
python3 setup_project.py
```

### 3. Train and Save Models
```bash
python3 train_and_save.py
```

### 4. Generate Comparison Data
```bash
python3 generate_comparison.py
```

### 5. Run Web Detector
```bash
python3 app.py
```
Open **http://127.0.0.1:5000** in your browser.

- **Insect Detector tab**: Upload/drag-drop an insect photo, see top-3 predictions from both models
- **Model Comparison tab**: Full metrics table, per-class breakdown, confusion matrices, and charts

## Run Full Pipeline (Without Web UI)

```bash
python3 run_pipeline.py
```
Trains both models, evaluates on test set, prints comparison table, and saves all plots to `outputs/`.

## Run Individual Models

```bash
python3 run_fuzzy.py     # Mamdani FIS only
python3 run_anfis.py     # ANFIS only
```

## Project Structure

```
sahil-SC/
├── app.py                    # Flask web app (detector + comparison UI)
├── config.py                 # Paths, constants, hyperparameters
├── setup_project.py          # Dataset extraction and validation
├── train_and_save.py         # Train both models and save to outputs/
├── generate_comparison.py    # Generate comparison JSON for web UI
├── run_pipeline.py           # Full pipeline (train + evaluate + plots)
├── run_fuzzy.py              # Run Mamdani FIS only
├── run_anfis.py              # Run ANFIS only
├── requirements.txt
├── templates/
│   └── index.html            # Web UI (detector + comparison tabs)
├── features/
│   ├── feature_utils.py      # Color, texture, shape feature extractors
│   └── extract_features.py   # Pipeline: load → extract → PCA → cache
├── models/
│   ├── fuzzy_classifier.py   # Mamdani FIS (One-vs-Rest, scikit-fuzzy)
│   └── anfis_model.py        # Custom ANFIS (TensorFlow/Keras)
├── evaluation/
│   ├── compare.py            # Metrics computation and comparison
│   └── visualize.py          # Confusion matrices, bar charts, plots
├── sample_images/            # 5 test images for quick testing
└── outputs/                  # Generated models, features cache, plots
```

## Results

| Metric | Mamdani FIS | ANFIS | Winner |
|--------|-------------|-------|--------|
| Accuracy | 9.4% | 30.1% | ANFIS |
| Precision (macro) | 9.9% | 29.5% | ANFIS |
| Recall (macro) | 9.4% | 29.9% | ANFIS |
| F1-Score (macro) | 9.4% | 29.3% | ANFIS |
| Training Time | 0.45s | 1.97s | FIS |
| Inference Time | 12.42s | 0.06s | ANFIS |

ANFIS outperforms Mamdani FIS across all classification metrics (~3x better accuracy). Both use hand-crafted features rather than learned CNN features, which limits absolute accuracy compared to deep learning approaches.

## Tech Stack

- Python 3.9
- TensorFlow 2.20 (custom ANFIS model)
- scikit-fuzzy (Mamdani FIS)
- scikit-learn (PCA, StandardScaler, metrics)
- OpenCV (image processing, feature extraction)
- scikit-image (LBP texture features)
- Flask (web UI)
- matplotlib / seaborn (visualizations)
