"""Local follow-up for ambiguous leaf scans. No extra API or model download."""
from collections import Counter
from dataclasses import dataclass

from triage import CROPS, THRESHOLD, photo_issue

# Only ask about signs for labels supported by these extension references.
SIGNS = {
    "Early_blight": ("Brown spots with rings like a target on older leaves",
                     "पुरानी पत्तियों के भूरे धब्बों में गोल छल्ले", "early-blight-tomato-and-potato"),
    "Leaf_Mold": ("Olive-brown fuzzy growth underneath yellow patches",
                  "पीले हिस्सों के नीचे जैतूनी-भूरी रोएँदार परत", "tomato-leaf-mold"),
    "Bacterial_spot": ("Tiny round brown spots with yellow edges",
                       "पीले किनारे वाले छोटे गोल भूरे धब्बे", "bacterial-spot-tomato-and-pepper"),
}


@dataclass(frozen=True)
class FollowUp:
    # Top choices for each view, always in MobileNet, DINOv2 order.
    pairs: tuple
    leads: tuple
    consistent: bool


def views(image):
    yield image
    w, h = image.size
    side = min(w, h, int(.85 * max(w, h)))
    yield image.crop((0, 0, side, side))
    yield image.crop((w-side, h-side, w, h))


def investigate(image, crop, mobile, field):
    if crop not in CROPS or photo_issue(image):
        return None
    pairs = []
    for view in views(image):
        a, b = mobile.predict(view)[0], field.predict(view)[0]
        if any(label.partition("___")[0] != crop for label, _ in (a, b)):
            if not pairs:
                return None
            continue
        pairs.append((a, b))
    votes = Counter(label for pair in pairs for label, _ in pair)
    consistent = (len(pairs) == 3 and len(votes) == 1 and
                  all(score >= THRESHOLD for pair in pairs[1:] for _, score in pair))
    leads = tuple(label for label, _ in votes.most_common() if not label.endswith("___healthy"))[:3]
    return FollowUp(tuple(pairs), leads, consistent) if leads else None
