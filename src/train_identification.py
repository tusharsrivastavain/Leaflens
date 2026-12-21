"""Train a crop and produce identifier separately from disease screening."""
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from fetch_identification import DEST, sample
from field_model import Encoder, ROOT, IDENTIFICATION, MIN_SCORE
from train_field import fingerprints, near_copy


def extract(rows):
    encoder = Encoder()
    seen = []
    splits = {"train": [], "test": []}
    # Reserve test images before filtering duplicates from the training split.
    for row in sorted(rows, key=lambda r: r["split"]):
        with Image.open(DEST / (row["key"] + ".jpg")) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        keys = fingerprints(image)
        if near_copy(keys[0], seen):
            continue
        seen.extend(keys)
        splits[row["split"]].append((encoder.features(image), row["label"]))
    return splits


def main():
    splits = extract(sample())
    x, y = zip(*splits["train"])
    xt, yt = zip(*splits["test"])
    with threadpool_limits(limits=1):
        model = LogisticRegression(C=16, max_iter=500, class_weight="balanced").fit(x, y)
        scores = model.predict_proba(xt)
    if set(y) != set(yt):
        raise ValueError("Incomplete class coverage")
    labels = np.asarray(model.classes_, dtype=str)
    correct = labels[scores.argmax(axis=1)] == yt
    shown = scores.max(axis=1) >= MIN_SCORE
    report = {"train": dict(Counter(y)), "threshold": MIN_SCORE}
    for kind in ["produce", "leaf"]:
        mask = np.array([label.startswith(kind + "/") for label in yt])
        report[kind] = dict(test=int(mask.sum()), correct=int(sum(mask & correct)),
                            shown=int(sum(mask & shown)), correct_shown=int(sum(mask & shown & correct)))
        print(kind, report[kind])
    np.savez_compressed(IDENTIFICATION, labels=labels, weights=model.coef_.astype("float32"),
                        bias=model.intercept_.astype("float32"))
    (ROOT / "docs/identification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
