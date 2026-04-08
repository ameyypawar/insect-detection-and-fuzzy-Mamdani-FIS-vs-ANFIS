"""Visualization: confusion matrices, bar charts, comparison plots."""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from config import OUTPUT_DIR, SHORT_NAMES


def plot_confusion_matrix(cm, model_name, class_names=None):
    """Plot and save a confusion matrix heatmap."""
    if class_names is None:
        class_names = SHORT_NAMES
    n = len(cm)
    class_names = class_names[:n]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=14)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    fname = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    path = os.path.join(OUTPUT_DIR, fname)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_metrics_comparison(metrics_fuzzy, metrics_anfis):
    """Side-by-side bar chart of main metrics."""
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    fuzzy_vals = [
        metrics_fuzzy["accuracy"],
        metrics_fuzzy["precision_macro"],
        metrics_fuzzy["recall_macro"],
        metrics_fuzzy["f1_macro"],
    ]
    anfis_vals = [
        metrics_anfis["accuracy"],
        metrics_anfis["precision_macro"],
        metrics_anfis["recall_macro"],
        metrics_anfis["f1_macro"],
    ]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, fuzzy_vals, width, label="Mamdani FIS", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, anfis_vals, width, label="ANFIS", color="#DD8452")

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — Classification Metrics", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "metrics_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_class_f1(metrics_fuzzy, metrics_anfis):
    """Horizontal bar chart: per-class F1 scores."""
    class_names = SHORT_NAMES
    f1_fuzzy = metrics_fuzzy["f1_per_class"]
    f1_anfis = metrics_anfis["f1_per_class"]
    n = min(len(class_names), len(f1_fuzzy), len(f1_anfis))
    class_names = class_names[:n]

    y = np.arange(n)
    height = 0.35

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(y - height / 2, f1_fuzzy[:n], height, label="Mamdani FIS", color="#4C72B0")
    ax.barh(y + height / 2, f1_anfis[:n], height, label="ANFIS", color="#DD8452")

    ax.set_xlabel("F1-Score", fontsize=12)
    ax.set_title("Per-Class F1-Score Comparison", fontsize=14)
    ax.set_yticks(y)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.legend(fontsize=11)
    ax.invert_yaxis()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "per_class_f1.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_time_comparison(metrics_fuzzy, metrics_anfis):
    """Bar chart comparing training and inference times."""
    labels = ["Training Time (s)", "Inference Time (s)"]
    fuzzy_vals = [metrics_fuzzy["train_time"], metrics_fuzzy["inference_time"]]
    anfis_vals = [metrics_anfis["train_time"], metrics_anfis["inference_time"]]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width / 2, fuzzy_vals, width, label="Mamdani FIS", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, anfis_vals, width, label="ANFIS", color="#DD8452")

    ax.set_ylabel("Time (seconds)", fontsize=12)
    ax.set_title("Training & Inference Time Comparison", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=11)

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.1f}s", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.1f}s", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "time_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def generate_all_plots(metrics_fuzzy, metrics_anfis):
    """Generate all comparison visualizations."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("\nGenerating plots...")
    plot_confusion_matrix(metrics_fuzzy["confusion_matrix"], "Mamdani FIS")
    plot_confusion_matrix(metrics_anfis["confusion_matrix"], "ANFIS")
    plot_metrics_comparison(metrics_fuzzy, metrics_anfis)
    plot_per_class_f1(metrics_fuzzy, metrics_anfis)
    plot_time_comparison(metrics_fuzzy, metrics_anfis)
    print("All plots saved to outputs/")
