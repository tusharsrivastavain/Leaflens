"""Exercise the audit without online services or live uploads."""
import io
import json
from dataclasses import replace
from pathlib import Path
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from review import Case, LABELS, benchmark, load_replay, make_case, rank_cases
from review_packet import blind_packet, outcome, read_answers
from triage import Screening, decide


def test_ranking_uses_distribution_and_ignores_references():
    two = Case("B", "Tomato", (("a", .6), ("b", .4)), b"", "a")
    three = Case("C", "Tomato", (("a", .65), ("b", .2), ("c", .15)), b"", "b")
    other = Case("A", "Potato", (("d", 1.), ("e", 0.)), b"", "d")
    cases = [two, three, other]
    assert rank_cases(cases) == [three, two, other]
    assert rank_cases(cases, True) == [three, other, two]
    assert [x.code for x in rank_cases([replace(c, reference=None) for c in cases])] == ["C", "B", "A"]
    assert benchmark(cases, 1)["random_expected"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        benchmark([replace(two, reference=None)], 1)


def test_replay_matches_published_screening_run():
    cases, n = load_replay()
    report = json.loads((ROOT / "docs/screening_additional.json").read_text())
    assert n == report["count"] == 86
    assert len(cases) == len({c.code for c in cases}) == report["policies"]["single_with_crop"]["shown"]
    assert all(len(c.scores) == 17 and sum(p for _, p in c.scores) == pytest.approx(1) for c in cases)
    assert all(c.confidence >= .60 and c.winner.split("___")[0] == c.crop for c in cases)
    available = [c for c in cases if c.photo]
    assert len(available) == 39
    sample = blind_packet(rank_cases(available, include_crops=True)[:5], demo=True)
    assert (ROOT / "docs/LeafLens-Review-Demo.html").read_text(encoding="utf-8") == sample
    assert all(not Image.open(io.BytesIO(c.photo)).getexif() for c in available)
    assert benchmark(available, 5) == dict(budget=5, total=11, entropy=2, include_crops=3,
                                          lowest_score=2, random_expected=pytest.approx(55/39))
    assert benchmark(cases, 5) == dict(budget=5, total=13, entropy=3, include_crops=3,
                                      lowest_score=2, random_expected=pytest.approx(65/45))
    assert len({x.crop for x in rank_cases(cases, True)[:5]}) == 3
    assert benchmark(cases, 10)["entropy"] == benchmark(cases, 10)["lowest_score"]
    assert benchmark(cases, len(cases))["entropy"] == 13


def test_blind_form_invariant_to_predictions_references_and_queue_order():
    cases = rank_cases([c for c in load_replay()[0] if c.photo])[:5]
    changed = [replace(c, reference=None, scores=tuple(reversed(c.scores)), field_support=None)
               for c in reversed(cases)]
    form = blind_packet(cases, True)
    assert form == blind_packet(changed, True)
    assert form.count("data:image/jpeg;base64,") == 5
    assert "PlantDoc" in form and "PlantDoc" not in blind_packet(cases, False)
    assert "fetch(" not in form


def test_second_model_orders_by_support_without_reference_labels():
    available = [c for c in load_replay()[0] if c.photo]
    checks = rank_cases(available, cross_check=True)
    assert [c.field_support for c in checks] == sorted(c.field_support for c in available)
    hidden = [replace(c, reference=None) for c in reversed(available)]
    assert [c.code for c in checks] == [c.code for c in rank_cases(hidden, cross_check=True)]
    assert len({c.crop for c in checks[:5]}) == 1
    stats = benchmark(available, 5, cross_check=True)
    assert stats["second_model"] == 5 and stats["second_model_crops"] == 3
    with pytest.raises(ValueError):
        rank_cases([replace(available[0], field_support=None)], cross_check=True)


def test_returned_answers_are_limited_to_current_cases_and_crop():
    cases = rank_cases(load_replay()[0])[:5]
    case = cases[0]

    def reply(choice, code=case.code):
        return json.dumps({"format": "leaflens-review-1", "mode": "demo",
                           "answers": {code: choice}}).encode()

    assert read_answers(reply("retake"), cases, True) == {case.code: "retake"}
    assert outcome(case, "visit") == "follow_up"
    assert outcome(case, case.winner) == "agree"
    assert outcome(case, case.reference) == "disagree"
    for raw in [reply("Potato___healthy"), reply("visit", "unknown"), reply(["retake"]),
                reply("<script>"), b"[]", b"x" * 65000, b"null"]:
        with pytest.raises(ValueError):
            read_answers(raw, cases, True)
    with pytest.raises(ValueError):
        read_answers(reply("other"), cases, False)


def test_only_accepted_scans_can_be_saved_and_metadata_is_removed():
    image = Image.new("RGB", (920, 700))
    image.info["comment"] = b"sensitive"
    with pytest.raises(ValueError):
        make_case(image, "Tomato", Screening("weak"))
    scores = [("Tomato___healthy", 1.)] + [(l, 0.) for l in LABELS if l != "Tomato___healthy"]
    result = decide(scores, "Tomato")
    case = make_case(image, "Tomato", result)
    assert len(case.code) == 12 and b"sensitive" not in case.photo
    assert max(Image.open(io.BytesIO(case.photo)).size) == 800
    assert make_case(image, "Tomato", result).code == case.code


def test_desk_review_stays_separate_from_private_cases():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    app.radio(key="language").set_value("en").run()
    app.segmented_control(key="workspace").set_value("desk").run()
    assert not app.exception
    app.toggle(key="second_True").set_value(True).run()
    assert not app.exception
    assert any("5 of 11" in item.value for item in app.markdown)
    app.toggle(key="include_True").set_value(True).run()
    app.slider[0].set_value(3).run()
    assert not app.exception
    app.selectbox[1].set_value("retake").run()
    next(b for b in app.button if b.label == "Record and compare").click().run()
    assert not app.exception and len(app.session_state["demo_answers"]) == 1
    app.radio(key="desk_source").set_value("live").run()
    assert not app.exception and "Scan your own leaf" in app.info[0].value
