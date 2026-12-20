"""Compare displayed predictions and referrals on identical images and runtime."""
import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageOps

from infer import ROOT, Interpreter, LeafClassifier
from triage import THRESHOLD, photo_issue, screen

POLICIES = ("single", "single_with_crop", "four_views_with_crop")


def four_views(clf, image, crop):
    """Experimental comparison only. Require a unanimous winner and mean score >= 60%."""
    if photo_issue(image):
        return None
    center = ImageOps.crop(image, (image.width // 10, image.height // 10) * 2)
    views = (image, ImageOps.mirror(image), center, ImageOps.mirror(center))
    winners = [clf.predict(v, top_k=1)[0] for v in views]
    label = winners[0][0]
    if label.partition("___")[0] != crop or any(name != label for name, _ in winners):
        return None
    return label if sum(score for _, score in winners) / len(views) >= THRESHOLD else None


def evaluate(clf, item, folder):
    truth = item["true_label"]
    # Simulate a grower who knows the crop. Never pass the disease to screen().
    crop = truth.partition("___")[0]
    with Image.open(folder / item["file"]) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    label, score = clf.predict(image, top_k=1)[0]
    single = label if score >= THRESHOLD else None
    result = screen(clf, image, crop)
    return {
        "photo": item.get("source", item["file"]),
        "true_label": truth,
        "single": single,
        "single_with_crop": result.advice_label if result.accepted else None,
        "four_views_with_crop": four_views(clf, image, crop),
        "reason": result.reason,
    }


def summarize(rows, policy):
    shown = [row for row in rows if row[policy] is not None]
    correct = sum(row[policy] == row["true_label"] for row in shown)
    return {
        "shown": len(shown), "correct": correct, "wrong": len(shown) - correct,
        "withheld": len(rows) - len(shown),
        "coverage": len(shown) / len(rows),
        "accuracy_when_shown": correct / len(shown) if shown else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "tests/field_photos/manifest.json")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/screening_demo.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    clf = LeafClassifier()
    rows = [evaluate(clf, item, args.manifest.parent) for item in manifest["images"]]
    if not rows:
        parser.error("Empty manifest")
    runtime = Interpreter.__module__.split(".")[0]
    report = {
        "model_sha256": hashlib.sha256((ROOT / "models/leaflens.tflite").read_bytes()).hexdigest(),
        "runtime": runtime, "runtime_version": version(runtime), "pillow": version("pillow"),
        "threshold": THRESHOLD, "crop_input": "correct crop assumed from manifest",
        "plantdoc_revision": manifest.get("revision"),
        "count": len(rows), "reasons": Counter(row["reason"] for row in rows),
        "policies": {name: summarize(rows, name) for name in POLICIES},
    }
    print(json.dumps(report, indent=2))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(dict(report, photos=rows), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
