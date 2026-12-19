"""Pytest suite for LeafLens core logic."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from advice import _ADVICE, get_advice, spoken_text  # noqa: E402
from infer import IMG_SIZE, LeafClassifier  # noqa: E402

CONFIDENCE_THRESHOLD = 0.60


def apply_confidence_gate(results, threshold=CONFIDENCE_THRESHOLD):
    """Mirror app.py confidence gate logic."""
    top_label, top_conf = results[0]
    if top_conf < threshold:
        return "_default", True
    return top_label, False


def test_advice_json_has_default_and_bilingual_fields():
    assert "_default" in _ADVICE
    for label, entry in _ADVICE.items():
        assert "en" in entry, f"{label} missing 'en'"
        assert "hi" in entry, f"{label} missing 'hi'"
        for lang in ("en", "hi"):
            assert isinstance(entry[lang]["name"], str) and entry[lang]["name"].strip()
            steps = entry[lang]["steps"]
            assert isinstance(steps, list) and len(steps) >= 1
            for step in steps:
                assert isinstance(step, str) and step.strip()


def test_advice_avoids_pesticide_doses():
    # Ensure advice never recommends numeric pesticide doses (e.g., ml/L, g/L, tsp, tbsp)
    dose_pattern = re.compile(r"\b\d+(\.\d+)?\s*(ml|g|gm|kg|oz|tsp|tbsp|liter|litre)\b", re.IGNORECASE)
    for label, entry in _ADVICE.items():
        for lang in ("en", "hi"):
            text = " ".join(entry[lang]["steps"])
            assert not dose_pattern.search(text), f"Possible dosage found in {label} ({lang}): {text}"


def test_disease_advice_mentions_officer_or_kvk():
    for label, entry in _ADVICE.items():
        if label.endswith("___healthy"):
            continue
        en_text = " ".join(entry["en"]["steps"]).lower()
        hi_text = " ".join(entry["hi"]["steps"])
        assert any(
            k in en_text for k in ("agriculture officer", "horticulture officer", "krishi vigyan kendra", "kvk")
        ), f"Missing expert-consult note in {label} (en)"
        assert any(
            k in hi_text for k in ("कृषि अधिकारी", "बागवानी अधिकारी", "कृषि विज्ञान केंद्र")
        ), f"Missing expert-consult note in {label} (hi)"


def test_every_model_label_has_advice_or_falls_back_cleanly():
    labels_path = ROOT / "models" / "labels.json"
    if not labels_path.exists():
        pytest.skip("models/labels.json not generated yet")
    labels = json.loads(labels_path.read_text())
    assert len(labels) > 0
    for label in labels:
        assert label in _ADVICE, f"Trained label '{label}' missing from data/advice.json"
        for lang in ("hi", "en"):
            a = get_advice(label, lang)
            assert a["name"] and len(a["steps"]) >= 1
            tts = spoken_text(label, lang)
            assert len(tts) > len(a["name"])


def test_unknown_label_falls_back_to_default():
    a_en = get_advice("UnknownCrop___Mystery_spot", "en")
    assert a_en["name"] == "UnknownCrop - Mystery spot"
    assert a_en["steps"] == _ADVICE["_default"]["en"]["steps"]

    a_hi = get_advice("UnknownCrop___Mystery_spot", "hi")
    assert a_hi["steps"] == _ADVICE["_default"]["hi"]["steps"]


def test_prepare_image_shape_and_dtype():
    dummy = Image.fromarray(np.random.randint(0, 256, (100, 150, 3), dtype=np.uint8))
    arr = LeafClassifier._prepare(dummy)
    assert arr.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3)
    assert arr.dtype == np.float32
    assert arr.min() >= 0.0 and arr.max() <= 255.0

    # Also handle RGBA PNG inputs cleanly
    rgba = Image.fromarray(np.random.randint(0, 256, (64, 64, 4), dtype=np.uint8), mode="RGBA")
    arr_rgba = LeafClassifier._prepare(rgba)
    assert arr_rgba.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3)


def test_tflite_inference_output_shape_and_probabilities():
    model_path = ROOT / "models" / "leaflens.tflite"
    labels_path = ROOT / "models" / "labels.json"
    if not model_path.exists() or not labels_path.exists():
        pytest.skip("TFLite model not exported yet")

    clf = LeafClassifier(model_path=model_path, labels_path=labels_path)
    img = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
    results = clf.predict(img, top_k=3)

    assert len(results) == 3
    for label, prob in results:
        assert label in clf.labels
        assert 0.0 <= prob <= 1.0
    # Probabilities should be sorted descending
    probs = [p for _, p in results]
    assert probs == sorted(probs, reverse=True)
    # Full output vector should sum close to 1
    assert sum(probs) <= 1.001


@pytest.mark.parametrize(
    "results,expected_label,expected_flagged",
    [
        ([("Tomato___Late_blight", 0.599), ("Tomato___Early_blight", 0.2), ("Tomato___healthy", 0.1)], "_default", True),
        ([("Tomato___Late_blight", 0.20), ("Tomato___Early_blight", 0.18), ("Tomato___healthy", 0.15)], "_default", True),
        ([("Tomato___Late_blight", 0.60), ("Tomato___Early_blight", 0.2), ("Tomato___healthy", 0.1)], "Tomato___Late_blight", False),
        ([("Potato___healthy", 0.95), ("Potato___Early_blight", 0.03), ("Potato___Late_blight", 0.02)], "Potato___healthy", False),
    ],
)
def test_confidence_gate(results, expected_label, expected_flagged):
    label, flagged = apply_confidence_gate(results)
    assert label == expected_label
    assert flagged is expected_flagged
