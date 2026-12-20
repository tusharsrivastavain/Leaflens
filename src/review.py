"""Prioritize an audit of displayed suggestions. No reference label enters the ranking."""
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "data" / "review"
LABELS = json.loads((ROOT / "models/labels.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Case:
    code: str
    crop: str
    scores: tuple
    photo: bytes = field(repr=False)
    reference: str | None = None
    field_support: float | None = None

    @property
    def winner(self):
        return self.scores[0][0]

    @property
    def confidence(self):
        return self.scores[0][1]

    @property
    def entropy(self):
        # Shannon entropy in bits. Close alternatives increase the value.
        return -sum(p * math.log2(p) for _, p in self.scores if p > 0)


def make_case(image, crop, result, reference=None, field_support=None):
    if not result.accepted or result.advice_label.partition("___")[0] != crop:
        raise ValueError("Only displayed matches can be audited")
    if {label for label, _ in result.scores} != set(LABELS):
        raise ValueError("Full model output required")
    small = image.copy()
    small.thumbnail((800, 800))
    small.info.clear()
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=86)
    photo = buf.getvalue()
    code = hashlib.sha256(crop.encode() + photo).hexdigest()[:12].upper()
    return Case(code, crop, result.scores, photo, reference, field_support)


def rank_cases(cases, include_crops=False, cross_check=False):
    if cross_check:
        if any(c.field_support is None or not 0 <= c.field_support <= 1 for c in cases):
            raise ValueError("Cross-check requires a score for each suggestion")
        ordered = sorted(cases, key=lambda c: (c.field_support, c.code))
    else:
        ordered = sorted(cases, key=lambda c: (-c.entropy, c.code))
    if not include_crops:
        return ordered
    # Reserve the first slot for each crop in priority order, then backfill.
    first, remaining = {}, []
    for case in ordered:
        if case.crop in first:
            remaining.append(case)
        else:
            first[case.crop] = case
    return [*first.values(), *remaining]


def benchmark(cases, budget, cross_check=False):
    if not 1 <= budget <= len(cases) or any(c.reference is None for c in cases):
        raise ValueError("Choose a valid budget and labelled set")

    def mismatches(items):
        return sum(c.winner != c.reference for c in items)

    total = mismatches(cases)
    counts = {
        "budget": budget,
        "total": total,
        "entropy": mismatches(rank_cases(cases)[:budget]),
        "include_crops": mismatches(rank_cases(cases, True)[:budget]),
        "lowest_score": mismatches(sorted(cases, key=lambda c: (c.confidence, c.code))[:budget]),
        "random_expected": total * budget / len(cases),
    }
    if cross_check:
        counts["second_model"] = mismatches(rank_cases(cases, cross_check=True)[:budget])
        counts["second_model_crops"] = mismatches(rank_cases(cases, True, True)[:budget])
    return counts


def load_replay():
    record = json.loads((REPLAY / "manifest.json").read_text(encoding="utf-8"))
    support_file = REPLAY / "field_support.json"
    supports = {}
    if support_file.exists():
        extra = json.loads(support_file.read_text(encoding="utf-8"))
        if extra["mobile_sha256"] == record["model_sha256"]:
            supports = extra["cases"]
    cases = []
    for row in record["cases"]:
        scores = tuple((label, p) for label, p in row["scores"])
        photo = b"" if row["excluded"] else (REPLAY / (row["code"] + ".jpg")).read_bytes()
        check = supports.get(row["code"], {})
        support = check.get("score") if check.get("label") == scores[0][0] else None
        cases.append(Case(row["code"], row["crop"], scores, photo, row["reference"], support))
    return cases, record["screened"]
