"""Offline, printable handoff for a local agriculture officer."""
import base64
import io
from html import escape

from PIL import Image, ImageOps

from advice import get_advice
from identification import names as identification_names

CROP_NAMES = {
    "Tomato": ("Tomato", "टमाटर"),
    "Potato": ("Potato", "आलू"),
    "Corn_(maize)": ("Maize", "मक्का"),
}
REASONS = {
    "disagreement": ("Models disagree. Please assess independently.",
                     "दोनों मॉडल के अनुमान अलग हैं। कृपया स्वतंत्र रूप से जाँच करें।"),
    "unknown": ("Crop not confirmed. Please identify the crop and assess the photo.",
                "फसल की पुष्टि नहीं हुई है। कृपया फसल की पहचान और फ़ोटो की जाँच करें।"),
    "unsupported": ("Disease screening unavailable for this photo. Please assess independently.",
                    "इस फ़ोटो पर रोग की जाँच उपलब्ध नहीं है। कृपया स्वतंत्र रूप से जाँच करें।"),
    "small": ("The image is too small. Use the original photo.", "फ़ोटो बहुत छोटी है। मूल फ़ोटो चुनें।"),
    "dark": ("The leaf is too dark. Move into daylight.", "फ़ोटो अँधेरी है। दिन की रोशनी में जाएँ।"),
    "bright": ("Too much glare. Move into open shade.", "बहुत चमक है। हल्की छाया में जाएँ।"),
    "detail": ("Very little detail is visible. Tap the leaf to focus.", "बारीकियाँ साफ़ नहीं हैं। पत्ती पर टैप करके फ़ोकस करें।"),
    "crop": ("The model and your crop selection disagree. Check the crop and retake the photo.",
             "मॉडल का अनुमान चुनी हुई फसल से मेल नहीं खाता। फसल जाँचें और फिर से फ़ोटो लें।"),
    "weak": ("The model could not identify a clear match. Try a closer view.",
             "मॉडल स्पष्ट पहचान नहीं कर सका। थोड़ा पास से फ़ोटो लें।"),
}
SPREAD = [
    ("Unsure", "पता नहीं"), ("One leaf", "एक पत्ती"), ("Several leaves", "कई पत्तियाँ"),
    ("Several plants", "कई पौधे"),
]


def read_photo(raw):
    if len(raw) > 12 * 1024**2:
        raise ValueError("Image exceeds 12 MB")
    with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG")) as src:
        if src.width * src.height > 24_000_000:
            raise ValueError("Image exceeds 24 MP")
        image = ImageOps.exif_transpose(src).convert("RGB")
        image.info.clear()
        return image


def field_note(image, crop, result, spread, demo=False, disagreement=False):
    """Embed only resampled pixels. No original filename, location tags or scripts."""
    preview = image.copy()
    preview.thumbnail((900, 680))
    buf = io.BytesIO()
    preview.save(buf, "JPEG", quality=87)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    crop_name = " / ".join(CROP_NAMES.get(crop, ("Unknown crop", "अज्ञात फसल")))
    if crop.startswith(("leaf/", "produce/")):
        crop_name = "Unconfirmed / अपुष्ट · " + " / ".join(identification_names(crop))
    if disagreement or result.reason == "disagreement":
        finding = " / ".join(REASONS["disagreement"])
    elif result.accepted:
        names = [get_advice(result.advice_label, lang)["name"] for lang in ("en", "hi")]
        finding = "Possible match / संभावित पहचान · " + " / ".join(names)
    else:
        finding = "No match shown / पहचान रोक दी गई · " + " / ".join(REASONS[result.reason])
    if result.observation:
        finding += " · Reported sign / बताया गया लक्षण · " + " / ".join(result.observation)
    credit = ("Demo · PlantDoc (Singh et al.) · CC BY 4.0 · Resized<br>"
              "https://github.com/pratikkayal/PlantDoc-Dataset" if demo else "")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LeafLens · Field note</title>
<style>body{{max-width:620px;margin:4% auto;padding:16px;color:#163e33;font:17px/1.5 system-ui}}
img{{width:100%;max-height:38vh;object-fit:contain;background:#eff5ee}}
h1{{font-size:25px}}article{{padding:16px;background:#eff5ee}}</style>
<h1>LeafLens · Field note / खेत का विवरण</h1>
<p>{escape(crop_name)} &nbsp; · &nbsp; {escape(' / '.join(SPREAD[spread]))}</p>
<img src="data:image/jpeg;base64,{data}" alt="Crop photo">
<p>Please review this photo and advise on the next step.<br>कृपया इस फ़ोटो की जाँच करके अगला कदम बताएँ।</p>
<article>{escape(finding)}</article>
<p>Confirm with a local agriculture officer before taking action.<br>
कोई भी कदम उठाने से पहले स्थानीय कृषि अधिकारी से पुष्टि करें।</p>
<small>{credit}</small></html>"""
