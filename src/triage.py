"""Conservative screening shared by Streamlit and the field comparison."""
from dataclasses import dataclass

import numpy as np

THRESHOLD = 0.60
CROPS = ("Tomato", "Potato", "Corn_(maize)")


@dataclass(frozen=True)
class Screening:
    reason: str
    scores: tuple = ()
    observation: tuple = ()

    @property
    def accepted(self):
        return self.reason == "match"

    @property
    def advice_label(self):
        return self.scores[0][0] if self.accepted else "_default"


def photo_issue(image):
    """Catch obvious capture failures. These heuristics cannot verify leaf identity."""
    if min(image.size) < 96:
        return "small"
    gray = np.asarray(image.convert("L").resize((128, 128)), dtype=float)
    if gray.mean() < 25:
        return "dark"
    if gray.mean() > 235:
        return "bright"
    if gray.std() < 8 or np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean() < 3:
        return "detail"
    return None


def decide(predictions, crop):
    """Compare the unconstrained winner with the grower's crop. Never renormalize."""
    label, score = predictions[0]
    if label.partition("___")[0] != crop:
        return Screening("crop")
    if not THRESHOLD <= score <= 1.0:
        return Screening("weak")
    return Screening("match", tuple(predictions))


def screen(classifier, image, crop):
    if crop not in CROPS:
        return Screening("unsupported")
    issue = photo_issue(image)
    if issue:
        return Screening(issue)
    # Preserve the whole distribution for review ordering, without a second inference.
    return decide(classifier.predict(image, top_k=len(classifier.labels)), crop)
