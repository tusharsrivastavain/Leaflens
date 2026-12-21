"""Offline agent control and server tests. No model downloads required."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import agent_runtime
from agent_runtime import VisionModel, pixels, free_memory
from leaf_agents import review_leaf, reference
from second_look import FollowUp
from setup_agents import fetch_verified

EARLY = "Tomato___Early_blight"
SPOT = "Tomato___Bacterial_spot"
REPORT = FollowUp((((EARLY, .51), (SPOT, .38)),), (EARLY, SPOT), False)


def sample():
    with Image.open(next((ROOT / "tests/field_photos").glob("03_*.jpg"))) as image:
        return image.convert("RGB")


class Scripted:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.calls = []

    def choose(self, prompt, options, image=None):
        self.calls.append((prompt, image))
        answer = next(self.answers)
        assert options.keys() == answer.keys()
        assert all(v in options[k] for k, v in answer.items())
        return answer


@pytest.mark.parametrize("verdict,expected", [("keep", EARLY), ("withhold", None)])
def test_zoom_lookup_and_veto(verdict, expected):
    model = Scripted({"subject": "leaf", "pattern": "brown patches", "zoom": "left"},
                     {"pattern": "rings"},
                     {"first": "Tomato - Early blight", "compare": "Tomato - Bacterial spot"},
                     {"check": "Tomato - Early blight"},
                     {"decision": verdict, "next": "close up"})
    image = sample()
    result = review_leaf(model, image, "Tomato", REPORT, ("reported symptom", "लक्षण"))
    assert result.priority == expected and result.references == (EARLY, SPOT)
    assert model.calls[1][1].width < image.width
    assert "reported symptom" in model.calls[2][0]
    assert reference(EARLY, "en")[0] in model.calls[3][0]
    assert reference(EARLY, "hi")[1].startswith("https://extension.umn.edu/")


def test_rejection_and_input_guards():
    model = Scripted({"subject": "reject", "pattern": "unclear", "zoom": "full"})
    assert review_leaf(model, sample(), "Potato", REPORT) is None
    assert review_leaf(model, Image.new("RGB", (64, 64)), "Tomato", REPORT) is None
    assert review_leaf(model, sample(), "Tomato", REPORT).status == "retake"
    assert len(model.calls) == 1


def test_memory_limits(tmp_path):
    (tmp_path / "meminfo").write_text("MemAvailable: 5000000 kB")
    (tmp_path / "memory.max").write_text("max")
    assert free_memory(tmp_path, tmp_path) == 5000000 * 1024
    (tmp_path / "memory.max").write_text("2048000")
    (tmp_path / "memory.current").write_text("1024000")
    assert free_memory(tmp_path, tmp_path) == 1024000


def test_rejects_unlisted_answers_and_checks_payload():
    class Client:
        def post(self, url, json, **kw):
            assert kw["allow_redirects"] is False
            assert json["json_schema"]["additionalProperties"] is False
            assert url == "http://127.0.0.1:9999/v1/chat/completions"
            return self

        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": json.dumps({"choice": "invented"})}}]}
    with pytest.raises(ValueError):
        VisionModel(Client(), "http://127.0.0.1:9999").choose("Pick", {"choice": ["a", "b"]})


def test_metadata_removed():
    im = sample().resize((950, 700))
    exif = Image.Exif()
    exif[270] = "private"
    im.info["exif"] = exif.tobytes()
    with Image.open(io.BytesIO(base64.b64decode(pixels(im).split(",")[1]))) as reduced:
        assert max(reduced.size) == 448 and not reduced.getexif()


def test_low_memory_skips_subprocess(monkeypatch):
    monkeypatch.setattr(agent_runtime, "backend", lambda: "cpu")
    monkeypatch.setattr(agent_runtime, "has_room", lambda: False)
    with pytest.raises(RuntimeError, match="memory"):
        with agent_runtime.agent_model("cpu"):
            pytest.fail("Started under memory pressure")


def test_build_resumes_and_reuses_a_verified_model(tmp_path, monkeypatch):
    import requests

    monkeypatch.setenv("LEAFLENS_BUILD_CACHE", str(tmp_path))
    digest = hashlib.sha256(b"abcdef").hexdigest()
    (tmp_path / (digest + ".part")).write_bytes(b"abc")
    calls = []

    def get(url, **kwargs):
        calls.append(kwargs["headers"])
        response = requests.Response()
        response.status_code = 206
        response.headers["Content-Range"] = "bytes 3-5/6"
        response._content = b"def"
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests, "get", get)
    for name in ("first", "second"):
        path = tmp_path / name / "model.bin"
        fetch_verified(path, "https://example.invalid/model", digest)
        assert path.read_bytes() == b"abcdef"
    assert calls == [{"Range": "bytes=3-"}]
