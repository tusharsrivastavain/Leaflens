"""Pytest suite for LeafLens core logic."""
import json
import io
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

from triage import decide, screen  # noqa: E402
from field_note import field_note, read_photo  # noqa: E402
from compare_screening import summarize  # noqa: E402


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
    result = decide(results, results[0][0].partition("___")[0])
    assert result.advice_label == expected_label
    assert result.accepted is not expected_flagged


@pytest.mark.parametrize("size,value,reason", [
    ((64, 64), 100, "small"), ((200, 200), 0, "dark"),
    ((200, 200), 255, "bright"), ((200, 200), 100, "detail"),
])
def test_bad_captures_stop_before_prediction(size, value, reason):
    img = Image.new("L", size, value)
    assert screen(None, img, "Tomato").reason == reason
    assert screen(None, img, "Wheat").reason == "unsupported"


def test_mismatch_never_forces_a_same_crop_label_or_leaks_disease():
    result = decide([("Potato___Late_blight", .91), ("Tomato___Late_blight", .09)], "Tomato")
    assert result.reason == "crop" and result.advice_label == "_default" and not result.scores
    note = field_note(Image.new("RGB", (120, 120)), "Tomato", result, 1)
    assert "blight" not in note.lower()
    assert "एक पत्ती" in note and "Tomato" in note and "data:image/jpeg" in note


def test_upload_rotation_metadata_and_invalid_image():
    raw = io.BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    exif[270] = "private"
    Image.new("RGB", (120, 180)).save(raw, "JPEG", exif=exif)
    image = read_photo(raw.getvalue())
    assert image.size == (180, 120) and not image.getexif()
    with pytest.raises(OSError):
        read_photo(b"not an image")


def test_comparison_counts_wrong_and_withheld_separately():
    rows = [{"true_label": "a", "p": value} for value in ["a", "b", None]]
    assert summarize(rows, "p") == dict(shown=2, correct=1, wrong=1, withheld=1,
                                      coverage=2/3, accuracy_when_shown=0.5)
    assert summarize(rows[-1:], "p")["accuracy_when_shown"] is None


def test_example_routes_and_language_switch():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.radio(key="language").set_value("en").run()
    app.segmented_control(key="source").set_value("demo").run()
    assert not app.exception
    assert any("Yellow leaf curl" in s.value for s in app.subheader)
    app.button(key="explain").click().run()
    assert not app.exception
    assert len(app.session_state["explanation"][1]) == 16
    app.selectbox(key="example").set_value("02").run()
    assert "disagree" in app.warning[0].value
    assert all(b.key != "explain" for b in app.button)
    app.selectbox(key="example").set_value("03").run()
    assert "closer" in app.warning[0].value
    app.radio(key="language").set_value("hi").run()
    assert not app.exception and "पहचान" in app.warning[0].value


def test_blur_tracks_original_class_when_winner_changes():
    from explain import tile_scores, sensitivity_map

    class TextureModel:
        labels = ["leaf", "other"]

        def predict(self, image, top_k):
            if image.getpixel((10, 10))[0] < 200:
                return [("other", .92), ("leaf", .08)]
            return [("leaf", .81), ("other", .19)]

    image = Image.new("RGB", (224, 224))
    image.putpixel((10, 10), (255, 255, 255))
    scores = tile_scores(TextureModel(), image, "leaf")
    assert scores == [.08] + [.81] * 15
    preview = sensitivity_map(image, .81, scores)
    assert preview.getpixel((20, 20))[0] > 0
    assert preview.getpixel((80, 20)) == image.getpixel((80, 20))
    assert image.getpixel((10, 10)) == (255, 255, 255)
