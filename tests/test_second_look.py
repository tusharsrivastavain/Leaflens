from pathlib import Path
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from field_note import field_note
from second_look import investigate, SIGNS
from triage import Screening


class Model:
    def __init__(self, *results):
        self.results = iter(results)

    def predict(self, image):
        return [next(self.results)]


def photo():
    with Image.open(next((ROOT / "tests/field_photos").glob("03_*.jpg"))) as image:
        return image.convert("RGB")


def test_second_look_never_forces_a_mismatched_crop():
    assert investigate(photo(), "Tomato", Model(("Potato___Late_blight", .95)),
                       Model(("Tomato___Early_blight", .85))) is None
    assert investigate(Image.new("RGB", (100, 100)), "Tomato", None, None) is None


def test_conflicting_views_are_only_leads():
    early, mold, spot = ("Tomato___Early_blight", .56), ("Tomato___Leaf_Mold", .7), ("Tomato___Bacterial_spot", .35)
    result = investigate(photo(), "Tomato", Model(early, mold, mold), Model(spot, mold, spot))
    assert result.leads == (mold[0], spot[0], early[0])
    assert not result.consistent
    note = field_note(photo(), "Tomato", Screening("weak", observation=SIGNS["Leaf_Mold"][:2]), 0)
    assert "Olive-brown" in note and "Leaf mold" not in note


def test_consistent_needs_both_models_and_two_strong_closeups():
    weak, strong = ("Tomato___Early_blight", .44), ("Tomato___Early_blight", .88)
    assert investigate(photo(), "Tomato", Model(weak,strong,strong), Model(weak,strong,strong)).consistent
    assert not investigate(photo(), "Tomato", Model(weak,strong,weak), Model(weak,strong,strong)).consistent
