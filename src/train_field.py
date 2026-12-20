"""Fit a linear classifier on frozen features. Use training folds only for tuning."""
import json
from collections import Counter

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from fetch_field import DEMO, DEST, blob_id
from fetch_training import FOLDER
from field_model import DIGEST, HEAD, ROOT, Encoder


def phash(image):
    """Low-frequency perceptual hash for approximate copy filtering."""
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    block = dctn(np.asarray(gray, dtype=float), norm="ortho")[:8, :8]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), "big")


def fingerprints(image):
    return (phash(image), phash(ImageOps.mirror(image)))


def near_copy(key, seen):
    return any((key ^ other).bit_count() <= 6 for other in seen)


def reserved_hashes():
    seen = []
    for folder in (DEMO, DEST):
        source = json.loads((folder / "manifest.json").read_bytes())
        for row in source["images"]:
            with Image.open(folder / row["file"]) as img:
                seen.extend(fingerprints(ImageOps.exif_transpose(img)))
    return seen


def extract(path, encoder):
    raw = path.read_bytes()
    if blob_id(raw) != path.stem:
        raise ValueError(f"Unexpected contents of {path.name}")
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGB")
    return encoder.features(img), fingerprints(img)


def training_data(encoder):
    manifest = json.loads((FOLDER / "manifest.json").read_bytes())
    reserved, seen = reserved_hashes(), []
    features, labels, skipped = [], [], Counter()
    for i, item in enumerate(manifest):
        path = FOLDER / item["file"]
        x, keys = extract(path, encoder)
        if near_copy(keys[0], reserved):
            skipped["similar_to_test"] += 1
        elif near_copy(keys[0], seen):
            skipped["similar_to_train"] += 1
        else:
            features.append(x)
            labels.append(item["label"])
        # Check against all earlier copies to keep near-duplicate chains out of CV.
        seen.extend(keys)
        if (i + 1) % 200 == 0:
            print(i + 1, "photos processed", flush=True)
    return np.asarray(features), np.asarray(labels), dict(skipped)


def fit_head(x, y, skipped):
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    trials = []
    labels = np.unique(y)
    for strength in (0.5, 2, 8, 32, 128, 512):
        model = LogisticRegression(C=strength, max_iter=500, tol=1e-6)
        scores = cross_val_predict(model, x, y, cv=folds, method="predict_proba")
        correct = labels[scores.argmax(axis=1)] == y
        shown = scores.max(axis=1) >= .60
        trials.append(dict(C=strength, log_loss=float(log_loss(y, scores)),
                           correct=int(correct.sum()), shown=int(shown.sum()),
                           shown_correct=int((shown & correct).sum())))
    chosen = min(trials, key=lambda r: r["log_loss"])["C"]
    model = LogisticRegression(C=chosen, max_iter=500, tol=1e-6).fit(x, y)
    np.savez(HEAD, labels=model.classes_, weights=model.coef_, bias=model.intercept_)
    report = dict(encoder_sha256=DIGEST, classes=dict(Counter(y.tolist())), photos=len(y),
                  near_duplicates_removed=skipped, folds=5, trials=trials, chosen_C=chosen)
    (ROOT / "docs/field_training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    data = training_data(Encoder())
    with threadpool_limits(limits=1):
        fit_head(*data)
