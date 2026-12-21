"""TFLite inference helper used by the app and by the CLI.

Usage:
    python src/infer.py path/to/leaf.jpg
"""
import json
import sys
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image

try:  # lightweight runtime if installed, otherwise full TensorFlow
    from tflite_runtime.interpreter import Interpreter
except ImportError:  # pragma: no cover
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter

IMG_SIZE = (224, 224)
ROOT = Path(__file__).resolve().parent.parent


class LeafClassifier:
    def __init__(self, model_path=None, labels_path=None):
        model_path = model_path or ROOT / "models" / "leaflens.tflite"
        labels_path = labels_path or ROOT / "models" / "labels.json"
        self.labels = json.loads(Path(labels_path).read_text())
        self.interpreter = Interpreter(model_path=str(model_path))
        self._lock = Lock()
        self.interpreter.allocate_tensors()
        self.input_idx = self.interpreter.get_input_details()[0]["index"]
        self.output_idx = self.interpreter.get_output_details()[0]["index"]

    @staticmethod
    def _prepare(image):
        image = image.convert("RGB").resize(IMG_SIZE)
        # The Keras model applies MobileNetV2 preprocessing internally,
        # so feed raw 0-255 float pixels.
        return np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)

    def predict(self, image, top_k=3):
        pixels = self._prepare(image)
        # Streamlit shares one interpreter between sessions.
        with self._lock:
            self.interpreter.set_tensor(self.input_idx, pixels)
            self.interpreter.invoke()
            probs = self.interpreter.get_tensor(self.output_idx)[0]
        order = np.argsort(probs)[::-1][:top_k]
        return [(self.labels[i], float(probs[i])) for i in order]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python src/infer.py <image>")
    clf = LeafClassifier()
    for label, p in clf.predict(Image.open(sys.argv[1])):
        print(f"{p:6.1%}  {label}")
