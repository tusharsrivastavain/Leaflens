"""Train a MobileNetV2 leaf-disease classifier (transfer learning).

Expected dataset layout (PlantVillage, one folder per class):

    data/plantvillage/
        Tomato___Late_blight/*.jpg
        Tomato___healthy/*.jpg
        ...

Usage:
    python src/train.py --data data/plantvillage --epochs 5 --fine-tune-epochs 5
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = (224, 224)


def build_datasets(data_dir, batch_size, seed=42, extra_train_dir=None, extra_weight=0.20):
    common = dict(
        validation_split=0.2,
        seed=seed,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        label_mode="int",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, subset="training", **common
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir, subset="validation", **common
    )
    class_names = train_ds.class_names
    steps_per_epoch = None

    if extra_train_dir:
        extra_ds = tf.keras.utils.image_dataset_from_directory(
            extra_train_dir,
            class_names=class_names,
            image_size=IMG_SIZE,
            batch_size=batch_size,
            label_mode="int",
            shuffle=True,
            seed=seed,
        )
        steps_per_epoch = int(tf.data.experimental.cardinality(train_ds).numpy())
        # Evenly mix field-photo batches (e.g. PlantDoc train) with PlantVillage
        # throughout every epoch without altering the PlantVillage validation split.
        train_ds = tf.data.Dataset.sample_from_datasets(
            [train_ds.repeat(), extra_ds.repeat()],
            weights=[1.0 - extra_weight, extra_weight],
            seed=seed,
        )

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        val_ds.prefetch(autotune),
        class_names,
        steps_per_epoch,
    )


def build_model(num_classes):
    augment = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomContrast(0.2),
        ],
        name="augment",
    )
    base = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = augment(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs), base


def evaluate(model, val_ds, class_names, out_dir):
    y_true, y_pred = [], []
    for images, labels in val_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    np.save(out_dir / "confusion_matrix.npy", confusion_matrix(y_true, y_pred))
    print(f"Validation accuracy: {report['accuracy']:.4f}")
    print(f"Macro F1:            {report['macro avg']['f1-score']:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/plantvillage")
    p.add_argument("--extra-train", default=None, help="Optional extra field-photo training dir (e.g. PlantDoc train)")
    p.add_argument("--extra-weight", type=float, default=0.20, help="Sampling weight for --extra-train batches")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--fine-tune-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default="models")
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names, steps_per_epoch = build_datasets(
        args.data,
        args.batch_size,
        extra_train_dir=args.extra_train,
        extra_weight=args.extra_weight,
    )
    print(f"{len(class_names)} classes found")
    (out_dir / "labels.json").write_text(json.dumps(class_names, indent=2))

    model, base = build_model(len(class_names))

    # Phase 1: train only the classification head
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
    )

    # Phase 2: fine-tune the top of the backbone at a low learning rate
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        steps_per_epoch=steps_per_epoch,
    )

    model.save(out_dir / "leaflens.keras")
    evaluate(model, val_ds, class_names, out_dir)
    print(f"Saved model, labels and metrics to {out_dir}/")


if __name__ == "__main__":
    main()
