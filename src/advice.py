"""Look up bilingual (English/Hindi) advice for a predicted class."""
import json
from pathlib import Path

ADVICE_PATH = Path(__file__).resolve().parent.parent / "data" / "advice.json"
_ADVICE = json.loads(ADVICE_PATH.read_text(encoding="utf-8"))


def get_advice(label, lang="hi"):
    """Return {'name': str, 'steps': [str, ...], 'needs_expert_review': bool}."""
    entry = _ADVICE.get(label)
    if entry is None:
        entry = _ADVICE["_default"]
        name = label.replace("___", " - ").replace("_", " ")
        return {
            "name": name,
            "steps": entry[lang]["steps"],
            "needs_expert_review": bool(entry.get("needs_expert_review", False)),
        }
    return {
        "name": entry[lang]["name"],
        "steps": entry[lang]["steps"],
        "needs_expert_review": bool(entry.get("needs_expert_review", False)),
    }


def spoken_text(label, lang="hi"):
    """One short paragraph suitable for text-to-speech."""
    a = get_advice(label, lang)
    sep = "। " if lang == "hi" else ". "
    prefix = "" if label == "_default" else ("संभावित पहचान। " if lang == "hi" else "Possible match. ")
    return prefix + a["name"] + sep + " ".join(a["steps"])
