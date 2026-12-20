"""Portable blind review. Only crop, picture, case ID and standard options leave the desk."""
import base64
import json
from html import escape
from pathlib import Path

from advice import get_advice
from field_note import CROP_NAMES
from review import LABELS

UNRESOLVED = {
    "retake": ("Request a new photo", "नई फ़ोटो चाहिए"),
    "visit": ("Examine the plant in person", "पौधे को सामने देखकर जाँचें"),
    "other": ("Other or unsure", "अन्य या पता नहीं"),
}


def choices(crop):
    return [*UNRESOLVED, *(label for label in LABELS if label.partition("___")[0] == crop)]


def display(choice, lang):
    if choice in UNRESOLVED:
        return UNRESOLVED[choice][lang == "hi"]
    return get_advice(choice, lang)["name"]


def outcome(case, choice):
    if choice in UNRESOLVED:
        return "follow_up"
    return "agree" if case.winner == choice else "disagree"


def blind_packet(cases, demo):
    cards = []
    # A neutral order prevents the file from signalling model uncertainty by position.
    for case in sorted(cases, key=lambda c: c.code):
        options = []
        for key in choices(case.crop):
            label = f'{display(key, "en")} / {display(key, "hi")}'
            options.append(f'<option value="{escape(key)}">{escape(label)}</option>')
        photo = base64.b64encode(case.photo).decode("ascii")
        cards.append(f"""
        <article>
        <header><b>{escape(' / '.join(CROP_NAMES[case.crop]))}</b><code>{escape(case.code)}</code></header>
        <img alt="Leaf / पत्ती" src="data:image/jpeg;base64,{photo}">
        <label>Independent assessment / आपकी राय
        <select name="{escape(case.code)}">
        <option value="">Choose / चुनें</option>{''.join(options)}</select></label></article>""")
    credit = ("Practice set · PlantDoc (Singh et al.) · CC BY 4.0 · Resized images<br>"
              "github.com/pratikkayal/PlantDoc-Dataset · creativecommons.org/licenses/by/4.0/" if demo else "")
    template = Path(__file__).with_name("review_form.html").read_text(encoding="utf-8")
    return (template.replace("@CARDS@", "".join(cards)).replace("@CREDIT@", credit)
            .replace("@MODE@", "demo" if demo else "live"))


def read_answers(raw, cases, demo):
    """Check the returned data against this workspace. Never trust a label from a file."""
    if len(raw) > 64_000:
        raise ValueError("File too large")
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid JSON") from exc
    if not isinstance(record, dict) or record.get("format") != "leaflens-review-1":
        raise ValueError("Wrong file format")
    if record.get("mode") != ("demo" if demo else "live"):
        raise ValueError("Wrong workspace")
    answers = record.get("answers")
    by_code = {c.code: c.crop for c in cases}
    if not isinstance(answers, dict) or not answers:
        raise ValueError("No answers")
    for code, answer in answers.items():
        if code not in by_code or answer not in choices(by_code[code]):
            raise ValueError("Unrecognised case or response")
    return answers
