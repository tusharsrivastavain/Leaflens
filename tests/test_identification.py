"""Regression tests for the unsure route and the field-note download."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from field_model import IDENTIFICATION
from field_note import field_note
from identification import SCREENABLE, names, suggest
from triage import Screening


def test_unknown_crop_keeps_both_inputs():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.radio(key="crop").set_value("other").run()
    assert not app.exception and len(app.get("file_uploader")) == 1
    app.segmented_control(key="source").set_value("camera").run()
    assert not app.exception and len(app.get("camera_input")) == 1


def test_identification_scope():
    with np.load(IDENTIFICATION, allow_pickle=False) as data:
        labels = set(data["labels"].tolist())
        assert data["weights"].shape == (45, 768)
        assert len(labels) == 45
        assert sum(key.startswith("produce/") for key in labels) == 32
        assert all(all(names(key)) for key in labels)
        assert set(SCREENABLE) == {"leaf/tomato", "leaf/potato", "leaf/corn"} <= labels
    assert suggest([("leaf/tomato", .49)]) is None
    assert suggest([("produce/tomato", .98)]) not in SCREENABLE


def test_notes_for_disagreement_and_unconfirmed_produce():
    photo = Image.new("RGB", (160, 160))
    assert "Models disagree" in field_note(photo, "Tomato", Screening("disagreement"), 0, True)
    note = field_note(photo, "produce/carrot", Screening("unsupported"), 0)
    assert "Unconfirmed" in note and "Carrot" in note and "गाजर" in note
    assert "Disease screening unavailable" in note
    assert "Unknown crop" in field_note(photo, "other", Screening("unknown"), 0)
