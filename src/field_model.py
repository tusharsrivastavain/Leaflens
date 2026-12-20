"""Optional local DINOv2 feature extractor and compact PlantDoc classifier."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ENCODER = ROOT / "data/plantdoc/dinov2-small.onnx"
HEAD = ROOT / "models/field_head.npz"
DIGEST = "7cfc69bd1874d20b9dbecdab057f21aeac7b90c2f560bd0fb66af86c78024f62"
URL = "https://huggingface.co/onnx-community/dinov2-small-ONNX/resolve/main/onnx/model_quantized.onnx"


def normalized(vector):
    return vector / max(np.linalg.norm(vector), 1e-12)


def pooled_scores(mobile, field):
    # Keep the mobile-only winner if the other model cannot represent it.
    second = dict(field)
    if mobile[0][0] not in second:
        return mobile
    return sorted(((label, (p + second.get(label, 0)) / 2) for label, p in mobile),
                  key=lambda pair: -pair[1])


class Encoder:
    def __init__(self):
        import onnxruntime as ort

        if hashlib.sha256(ENCODER.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Unexpected DINOv2 encoder. Run python src/field_model.py")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(ENCODER), options, providers=["CPUExecutionProvider"])

    def features(self, image):
        # Standard ImageNet normalization, short side 256, square 224 center crop.
        image = ImageOps.fit(image.convert("RGB"), (224, 224),
                             method=Image.Resampling.BICUBIC, bleed=0.0625)
        rgb = np.asarray(image, np.float32) / 255.0
        pixels = (rgb - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        tokens = self.session.run(None, {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0][0]
        return np.concatenate((normalized(tokens[0]), normalized(tokens[1:].mean(axis=0))))


class FieldClassifier:
    def __init__(self):
        self.encoder = Encoder()
        with np.load(HEAD, allow_pickle=False) as data:
            self.labels = data["labels"].tolist()
            self.weights = data["weights"]
            self.bias = data["bias"]

    def predict(self, image):
        logits = self.weights @ self.encoder.features(image) + self.bias
        scores = np.exp(logits - max(logits))
        scores /= scores.sum()
        return [(self.labels[i], float(scores[i])) for i in np.argsort(-scores)]


if __name__ == "__main__":
    import requests

    if not ENCODER.exists() or hashlib.sha256(ENCODER.read_bytes()).hexdigest() != DIGEST:
        response = requests.get(URL, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != DIGEST:
            raise ValueError("Unexpected encoder checksum")
        ENCODER.parent.mkdir(parents=True, exist_ok=True)
        ENCODER.write_bytes(response.content)
    print("Verified", ENCODER.name)
