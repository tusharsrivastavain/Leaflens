"""Reproduce the offline PlantDoc replay from the additional split."""
import hashlib
import json
from importlib.metadata import version

from fetch_field import DEST, blob_id
from field_note import read_photo
from infer import Interpreter, LeafClassifier
from review import REPLAY, ROOT, benchmark, make_case, rank_cases
from review_packet import blind_packet
from triage import THRESHOLD, screen

# Visual inspection of the pinned source files. Retain every score for the
# benchmark, but do not put these images into the independent review exercise.
SKIP_PREVIEW = {
    "bc55e52987a8a3a5f24af02f28329b7cd0f6e903": "slide with diagnosis",
    "543deb73b05c0df7e03ea1777cf507a02cd21701": "stock watermark",
    "fb4b3f6fd1c3a5fe159897590f9021b679378992": "stock watermark",
    "f6b938831e52e6f7f0ad838db8b097f4bee2b644": "stock watermark",
    "736094e82dd0c756662f90dc7b30d56c3fc3fbd1": "stock watermark",
    "18532d233613fabae9453c8f7479ece4fb250eca": "stock watermark",
}


def main():
    dataset = json.loads((DEST / "manifest.json").read_text(encoding="utf-8"))
    classifier = LeafClassifier()
    cases, rows = [], []
    for item in dataset["images"]:
        path = DEST / item["file"]
        raw = path.read_bytes()
        if blob_id(raw) != path.stem:
            raise ValueError(f"Unexpected source image {path}")
        image = read_photo(raw)
        crop = item["true_label"].partition("___")[0]
        result = screen(classifier, image, crop)
        if not result.accepted:
            continue
        case = make_case(image, crop, result, item["true_label"])
        cases.append(case)
        rows.append(dict(code=case.code, crop=crop, scores=case.scores, reference=case.reference,
                         source=item["download_url"], excluded=SKIP_PREVIEW.get(path.stem)))
    if len({c.code for c in cases}) != len(cases):
        raise ValueError("Duplicate case in replay")
    runtime = Interpreter.__module__.split(".")[0]
    record = {
        "source": "PlantDoc (Singh et al.), CC BY 4.0. Previews resized and re-encoded.",
        "revision": dataset["revision"],
        "model_sha256": hashlib.sha256((ROOT / "models/leaflens.tflite").read_bytes()).hexdigest(),
        "runtime": runtime, "version": version(runtime), "pillow": version("pillow"),
        "threshold": THRESHOLD, "screened": len(dataset["images"]), "cases": rows,
    }
    REPLAY.mkdir(exist_ok=True)
    previews = [c for c, row in zip(cases, rows) if not row["excluded"]]
    for case in previews:
        (REPLAY / (case.code + ".jpg")).write_bytes(case.photo)
    (REPLAY / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    form = blind_packet(rank_cases(previews, include_crops=True)[:5], demo=True)
    (ROOT / "docs" / "LeafLens-Review-Demo.html").write_text(form, encoding="utf-8")
    print(f"{len(cases)} displayed suggestions from {record['screened']} photos")
    for group in (cases, previews):
        print(f"Review pool of {len(group)}")
        for k in (5, 10, 15, 20, len(group)):
            if k <= len(group):
                print(benchmark(group, k))


if __name__ == "__main__":
    main()
