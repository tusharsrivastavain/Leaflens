"""Compare mobile screening with an optional field classifier on the same inputs."""
import hashlib
import json

from fetch_field import DEMO, DEST
from field_model import DIGEST, HEAD, ROOT, FieldClassifier, pooled_scores
from field_note import read_photo
from infer import LeafClassifier
from review import REPLAY, benchmark, load_replay
from triage import THRESHOLD, decide, photo_issue


def evaluate(image, crop, mobile, field):
    a, b = mobile.predict(image, len(mobile.labels)), field.predict(image)
    combined = pooled_scores(a, b)
    same = a[0][0] == b[0][0]
    issue = photo_issue(image)

    def shown(pred):
        result = decide(pred, crop)
        return result.advice_label if not issue and result.accepted else None

    return {
        "mobile": shown(a),
        "field_only": shown(b),
        "averaged": shown(combined),
        "agreement": shown(combined) if same else None,
        "field_support": dict(b).get(a[0][0]),
        "mobile_top": a[0], "field_top": b[0], "issue": issue,
    }


def summarize(rows, key):
    shown = [r for r in rows if r[key] is not None]
    correct = sum(r[key] == r["truth"] for r in shown)
    return {"shown": len(shown), "correct": correct, "wrong": len(shown)-correct,
            "withheld": len(rows)-len(shown), "accuracy_when_shown": correct / len(shown) if shown else None}


def export_cross_checks(report):
    # Match predictions to cases using image sources, never dataset labels.
    sources = json.loads((DEST / "manifest.json").read_bytes())["images"]
    files = {row["download_url"]: row["file"] for row in sources}
    by_file = {row["photo"]: row for row in report["additional"]["photos"]}
    manifest = json.loads((REPLAY / "manifest.json").read_bytes())
    if manifest["model_sha256"] != report["mobile_sha256"]:
        raise ValueError("Rebuild the replay with src/build_review.py first")
    checks = {}
    for case in manifest["cases"]:
        row = by_file[files[case["source"]]]
        if case["scores"][0][0] != row["mobile"] or row["field_support"] is None:
            raise ValueError("Incompatible suggestion. Rebuild replay with the same runtime first")
        checks[case["code"]] = dict(label=row["mobile"], score=row["field_support"])
    data = {k: report[k] for k in ("mobile_sha256", "encoder_sha256", "head_sha256")}
    data["cases"] = checks
    (REPLAY / "field_support.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    cases, _ = load_replay()
    for name, group in (("all_shown", cases), ("exercise", [c for c in cases if c.photo])):
        report[name] = [benchmark(group, k, cross_check=True) for k in range(1, len(group) + 1)]
        print(name, report[name][4])


def main():
    mobile, field = LeafClassifier(), FieldClassifier()
    report = {"encoder_sha256": DIGEST, "threshold": THRESHOLD,
              "head_sha256": hashlib.sha256(HEAD.read_bytes()).hexdigest(),
              "mobile_sha256": hashlib.sha256((ROOT / "models/leaflens.tflite").read_bytes()).hexdigest(),
              "assumption": "Correct crop supplied. The two sets have been used during development."}
    for name, folder in (("additional", DEST), ("demo", DEMO)):
        rows = []
        for item in json.loads((folder / "manifest.json").read_bytes())["images"]:
            truth = item["true_label"]
            crop = truth.partition("___")[0]
            row = evaluate(read_photo((folder / item["file"]).read_bytes()), crop, mobile, field)
            rows.append(dict(photo=item["file"], truth=truth, **row))
        summary = {key: summarize(rows, key) for key in ("mobile", "field_only", "averaged", "agreement")}
        print(name, json.dumps(summary, indent=2))
        report[name] = {"policies": summary, "photos": rows}
    export_cross_checks(report)
    (ROOT / "docs/field_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
