"""Convert the trained Keras model to a small, quantized TFLite file for offline use.

Usage:
    python src/export_tflite.py --model models/leaflens.keras --out models/leaflens.tflite
"""
import argparse
from pathlib import Path

import tensorflow as tf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/leaflens.keras")
    p.add_argument("--out", default="models/leaflens.tflite")
    args = p.parse_args()

    model = tf.keras.models.load_model(args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range quantization
    tflite_model = converter.convert()

    out = Path(args.out)
    out.write_bytes(tflite_model)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
