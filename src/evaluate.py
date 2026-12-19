"""Evaluate the trained LeafLens model on the PlantVillage validation split.

Generates:
    docs/confusion_matrix.png
    docs/per_class_f1.png
    docs/eval_summary.json

And prints validation accuracy, macro F1, and the 5 most-confused class pairs.

Usage:
    python src/evaluate.py --data data/plantvillage --model models/leaflens.keras --docs docs
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (224, 224)


def short_label(name: str) -> str:
    """Shorten PlantVillage class names for readable plot labels."""
    return (
        name.replace("Corn_(maize)___", "Maize - ")
        .replace("Pepper,_bell___", "Pepper - ")
        .replace("___", " - ")
        .replace("Cercospora_leaf_spot Gray_leaf_spot", "Gray leaf spot")
        .replace("Spider_mites Two-spotted_spider_mite", "Spider mites")
        .replace("Tomato_Yellow_Leaf_Curl_Virus", "Yellow leaf curl virus")
        .replace("Tomato_mosaic_virus", "Mosaic virus")
        .replace("_", " ")
        .strip()
    )


def load_val_dataset(data_dir, batch_size=32, seed=42):
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="int",
        shuffle=True,
    )
    return val_ds, val_ds.class_names


def top_confused_pairs(cm, class_names, k=5):
    """Return top-k off-diagonal (true, pred, count) confusion pairs."""
    pairs = []
    n = len(class_names)
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append((class_names[i], class_names[j], int(cm[i, j])))
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:k]


def plot_confusion_matrix(cm, class_names, out_path):
    labels = [short_label(c) for c in class_names]
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * 0.65), max(9, len(labels) * 0.6)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("LeafLens Validation Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(int(val)),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if val > thresh else "black",
                )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_per_class_f1(report, class_names, out_path):
    items = [(short_label(c), report[c]["f1-score"]) for c in class_names]
    items.sort(key=lambda x: x[1])
    labels = [x[0] for x in items]
    scores = [x[1] for x in items]
    macro_f1 = report["macro avg"]["f1-score"]

    fig, ax = plt.subplots(figsize=(10, max(6, len(labels) * 0.38)))
    colors = ["#2e7d32" if s >= 0.90 else "#f9a825" if s >= 0.80 else "#c62828" for s in scores]
    bars = ax.barh(labels, scores, color=colors)
    ax.axvline(macro_f1, color="#1565c0", linestyle="--", linewidth=1.5, label=f"Macro F1 = {macro_f1:.4f}")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("F1 Score")
    ax.set_title("LeafLens Per-Class Validation F1 Score")
    ax.legend(loc="lower right")

    for bar, score in zip(bars, scores):
        ax.text(score + 0.01, bar.get_y() + bar.get_height() / 2, f"{score:.4f}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/plantvillage")
    p.add_argument("--model", default="models/leaflens.keras")
    p.add_argument("--labels", default="models/labels.json")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--docs", default="docs")
    args = p.parse_args()

    docs_dir = Path(args.docs)
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Use the exact same validation_split=0.2, seed=42, shuffle=True as train.py
    # so the validation subset matches train.py identically.
    val_ds, class_names = load_val_dataset(args.data, batch_size=args.batch_size, seed=42)
    expected_labels = json.loads(Path(args.labels).read_text())
    if class_names != expected_labels:
        raise ValueError(f"Class name mismatch!\nDataset: {class_names}\nLabels:  {expected_labels}")

    model = tf.keras.models.load_model(args.model)

    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    pairs = top_confused_pairs(cm, class_names, k=5)

    plot_confusion_matrix(cm, class_names, docs_dir / "confusion_matrix.png")
    plot_per_class_f1(report, class_names, docs_dir / "per_class_f1.png")

    summary = {
        "num_classes": len(class_names),
        "val_samples": len(y_true),
        "accuracy": report["accuracy"],
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "top_5_confused_pairs": [
            {"true": t, "predicted": pr, "count": c} for t, pr, c in pairs
        ],
    }
    (docs_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))

    # Also keep models/metrics.json and confusion_matrix.npy up to date
    models_dir = Path(args.model).parent
    (models_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    np.save(models_dir / "confusion_matrix.npy", cm)

    print(f"Validation samples:  {len(y_true)}")
    print(f"Validation accuracy: {report['accuracy']:.4f}")
    print(f"Macro F1:            {report['macro avg']['f1-score']:.4f}")
    print(f"Weighted F1:         {report['weighted avg']['f1-score']:.4f}")
    print("\nTop 5 most-confused class pairs (true -> predicted: count):")
    for t, pr, c in pairs:
        print(f"  {short_label(t)} -> {short_label(pr)}: {c}")
    print(f"\nSaved plots to {docs_dir}/confusion_matrix.png and {docs_dir}/per_class_f1.png")


if __name__ == "__main__":
    main()
