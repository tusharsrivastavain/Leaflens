"""Field model tests run offline. Training photos are not required."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fetch_training import records
from field_model import ENCODER, HEAD, FieldClassifier, pooled_scores
from field_note import field_note
from triage import decide
from train_field import fingerprints, near_copy


def test_data_selection_removes_leaks_and_ambiguous_duplicates():
    def item(name, key):
        return {"path": name, "sha": key, "type": "blob"}
    files = [
        item("train/a/one", "1"), item("train/b/two", "1"),
        item("train/a/three", "2"), item("test/other/repeat", "2"),
        item("train/b/four", "3"), item("train/b/five", "3"),
        item("train/c/six", "4"),
    ]
    assert records(files, {"a": "A", "b": "B"}) == [
        {"file": "3.jpg", "label": "B", "source": "train/b/five"}
    ]


def test_near_duplicate_filter_handles_resize_and_horizontal_flip():
    with Image.open(next((ROOT / "tests/field_photos").glob("11_*.jpg"))) as original:
        transformed = ImageOps.mirror(original).resize((300, 150))
        assert near_copy(fingerprints(transformed)[0], fingerprints(original))
    assert near_copy(0, [63])
    assert not near_copy(0, [127])


def test_pool_aligns_by_label_and_preserves_unsupported_winner():
    first = [("a", .60), ("b", .35), ("c", .05)]
    scores = pooled_scores(first, [("b", .90), ("a", .10)])
    assert [label for label, _ in scores] == ["b", "a", "c"]
    assert [p for _, p in scores] == pytest.approx([.625, .35, .025])
    assert pooled_scores(first, [("b", .99), ("c", .01)]) == first


def test_disagreement_note_does_not_suggest_a_disease():
    result = decide([("Tomato___Early_blight", .90)], "Tomato")
    note = field_note(Image.new("RGB", (160, 160)), "Tomato", result, 0, disagreement=True)
    assert "Models disagree" in note and "अलग हैं" in note and "blight" not in note.lower()


def test_mobile_works_without_optional_encoder(monkeypatch):
    from streamlit.testing.v1 import AppTest
    import field_model

    monkeypatch.setattr(field_model, "ENCODER", ROOT / "missing-test-encoder.onnx")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.radio(key="language").set_value("en").run()
    app.segmented_control(key="source").set_value("demo").run()
    assert not app.exception and any("Yellow leaf curl" in s.value for s in app.subheader)


@pytest.mark.skipif(not ENCODER.exists(), reason="Optional encoder is not installed")
def test_real_field_head_returns_normalized_distribution():
    pytest.importorskip("onnxruntime")
    assert HEAD.exists()
    field = FieldClassifier()
    with Image.open(next((ROOT / "tests/field_photos").glob("16_*.jpg"))) as image:
        results = field.predict(image)
    assert len(results) == len(set(field.labels)) == 13
    assert sum(p for _, p in results) == pytest.approx(1)
    assert np.isfinite([p for _, p in results]).all()
    assert results == sorted(results, key=lambda r: -r[1])


@pytest.mark.skipif(not ENCODER.exists(), reason="Optional encoder is not installed")
def test_scan_disagreement_uses_general_guidance():
    pytest.importorskip("onnxruntime")
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    app.radio(key="language").set_value("en").run()
    app.segmented_control(key="source").set_value("demo").run()
    app.selectbox(key="example").set_value("06").run()
    assert not app.exception and "disagree" in app.warning[0].value
    assert any("clearer" in item.value for item in app.markdown)
