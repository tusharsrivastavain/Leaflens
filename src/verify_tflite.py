"""Verify TFLite model agreement against the Keras model on validation images.

Usage:
    python src/verify_tflite.py --data data/plantvillage --keras models/leaflens.keras --tflite models/leaflens.tflite --num-images 300
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter

IMG_SIZE = (224, 224)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/plantvillage")
    p.add_argument("--keras", default="models/leaflens.keras")
    p.add_argument("--tflite", default="models/leaflens.tflite")
    p.add_argument("--num-images", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="docs/tflite_verification.json")
    args = p.parse_args()

    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.data,
        validation_split=0.2,
        subset="validation",
        seed=args.seed,
        image_size=IMG_SIZE,
        batch_size=32,
        label_mode="int",
        shuffle=True,
    )

    images_list, labels_list = [], []
    for imgs, lbls in val_ds:
        images_list.append(imgs.numpy().astype(np.float32))
        labels_list.append(lbls.numpy())
        if sum(len(x) for x in labels_list) >= args.num_images:
            break

    images = np.concatenate(images_list, axis=0)[: args.num_images]
    labels = np.concatenate(labels_list, axis=0)[: args.num_images]

    keras_model = tf.keras.models.load_model(args.keras)
    keras_probs = keras_model.predict(images, verbose=0)
    keras_preds = np.argmax(keras_probs, axis=1)

    interpreter = Interpreter(model_path=str(args.tflite))
    interpreter.allocate_tensors()
    input_idx = interpreter.get_input_details()[0]["index"]
    output_idx = interpreter.get_output_details()[0]["index"]

    tflite_preds = []
    tflite_max_probs = []
    for i in range(len(images)):
        sample = np.expand_dims(images[i], axis=0)
        interpreter.set_tensor(input_idx, sample)
        interpreter.invoke()
        probs = interpreter.get_tensor(output_idx)[0]
        tflite_preds.append(int(np.argmax(probs)))
        tflite_max_probs.append(float(np.max(probs)))
    tflite_preds = np.array(tflite_preds)

    agree = int(np.sum(keras_preds == tflite_preds))
    total = len(images)
    agreement_rate = agree / total
    keras_acc = float(np.mean(keras_preds == labels))
    tflite_acc = float(np.mean(tflite_preds == labels))

    keras_bytes = Path(args.keras).stat().st_size
    tflite_bytes = Path(args.tflite).stat().st_size

    result = {
        "num_images": total,
        "top1_agreement_count": agree,
        "top1_agreement_rate": agreement_rate,
        "keras_subset_accuracy": keras_acc,
        "tflite_subset_accuracy": tflite_acc,
        "keras_size_bytes": keras_bytes,
        "keras_size_mb": round(keras_bytes / 1e6, 2),
        "tflite_size_bytes": tflite_bytes,
        "tflite_size_mb": round(tflite_bytes / 1e6, 2),
        "compression_ratio": round(keras_bytes / tflite_bytes, 2) if tflite_bytes else None,
        "runtime": Interpreter.__module__,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))

    print(f"Runtime used:            {result['runtime']}")
    print(f"Validation images tested:{total}")
    print(f"Top-1 agreement:         {agree}/{total} ({agreement_rate:.4f})")
    print(f"Keras subset accuracy:   {keras_acc:.4f}")
    print(f"TFLite subset accuracy:  {tflite_acc:.4f}")
    print(f"Keras size:              {result['keras_size_mb']:.2f} MB")
    print(f"TFLite size:             {result['tflite_size_mb']:.2f} MB ({result['compression_ratio']}x smaller)")


if __name__ == "__main__":
    main()
