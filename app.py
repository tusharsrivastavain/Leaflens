"""LeafLens - Streamlit demo app.

Run:
    streamlit run app.py
"""
import csv
import hashlib
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))

from advice import get_advice, spoken_text  # noqa: E402
from agent_ui import agent_panel  # noqa: E402
from field_note import CROP_NAMES, REASONS, SPREAD, field_note, read_photo  # noqa: E402
from field_model import ENCODER, HEAD, IDENTIFICATION, Encoder, FieldClassifier  # noqa: E402
from identification import SCREENABLE, names, suggest  # noqa: E402
from follow_up_ui import follow_up  # noqa: E402
from generate_audio import audio_path  # noqa: E402
from review_ui import review_desk, save_for_review  # noqa: E402
from triage import CROPS, Screening, photo_issue, screen  # noqa: E402

ROOT = Path(__file__).resolve().parent
FEEDBACK_LOG = ROOT / "data" / "feedback_log.csv"
SAMPLES = ROOT / "tests" / "field_photos"

st.set_page_config(page_title="LeafLens", page_icon="🌿", layout="centered")


@st.cache_resource
def load_model():
    from infer import LeafClassifier

    return LeafClassifier()


@st.cache_resource
def load_encoder():
    return Encoder()


@st.cache_resource
def load_field_model(head=HEAD):
    return FieldClassifier(head, load_encoder())


def check_suggestion(image, image_id, label):
    """Score the exact suggestion, without promoting a competing diagnosis."""
    if not (ENCODER.is_file() and HEAD.is_file()):
        return None, False
    try:
        classifier = load_field_model()
        if label not in classifier.labels:
            st.caption(t("This class is outside the second model's coverage.",
                         "दूसरे मॉडल में यह श्रेणी शामिल नहीं है।"))
            return None, False
        if st.session_state.get("field_check", (None,))[0] != image_id:
            st.session_state.field_check = (image_id, classifier.predict(image))
        predictions = st.session_state.field_check[1]
    except (ImportError, OSError, ValueError, RuntimeError):
        st.caption(t("Second model unavailable. Showing the original scan only.",
                     "दूसरा मॉडल उपलब्ध नहीं है। केवल पहला अनुमान दिखाया गया है।"))
        return None, False
    score = dict(predictions)[label]
    disagree = predictions[0][0] != label
    if disagree:
        st.warning(t(f"The models disagree. The second model scored this suggestion {score:.1%}. Ask an officer to check the leaf.",
                     f"दोनों मॉडल के अनुमान अलग हैं। दूसरे मॉडल ने इस अनुमान को {score:.1%} दिया। कृषि अधिकारी से जाँच कराएँ।"))
    else:
        st.caption(t(f"The second model ranks the same match first ({score:.1%}). Both can be wrong.",
                     f"दूसरे मॉडल में भी यही अनुमान पहले स्थान पर है ({score:.1%})। दोनों गलत हो सकते हैं।"))
    return score, disagree


def voice(label, lang):
    cached = audio_path(label, lang)
    if cached.exists() and cached.stat().st_size:
        st.audio(cached.read_bytes(), format="audio/mp3")
    elif st.button(t("Generate voice online", "ऑनलाइन आवाज़ बनाएँ"),
                   help=t("Only the guidance text goes to Google Translate.",
                          "केवल सलाह का पाठ Google Translate को भेजा जाता है।")):
        try:
            from gtts import gTTS

            buf = io.BytesIO()
            gTTS(text=spoken_text(label, lang), lang=lang, timeout=8).write_to_fp(buf)
            st.audio(buf.getvalue(), format="audio/mp3")
        except Exception:
            st.info(t("Audio unavailable. Read the steps above.", "आवाज़ उपलब्ध नहीं है। ऊपर दिए गए चरण पढ़ें।"))


def log_feedback(image_bytes, pred_label, conf, lang, was_correct):
    FEEDBACK_LOG.parent.mkdir(parents=True, exist_ok=True)
    write_header = not FEEDBACK_LOG.exists()
    img_hash = hashlib.sha256(image_bytes).hexdigest()[:12]
    with FEEDBACK_LOG.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp_utc", "image_sha256_12", "predicted_label", "confidence", "lang", "feedback"])
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            img_hash,
            pred_label,
            f"{conf:.4f}",
            lang,
            "yes" if was_correct else "no",
        ])


def t(en, hi):
    return hi if lang == "hi" else en


def photo_input():
    source = st.segmented_control(
        t("Photo source", "फ़ोटो का स्रोत"), ["upload", "camera", "demo"],
        format_func={"upload": t("Upload", "अपलोड"), "camera": t("Camera", "कैमरा"),
                     "demo": t("Examples", "उदाहरण")}.get,
        default="upload", key="source", width="stretch", required=True,
    )
    if source == "demo":
        samples = {
            "11": ("Tomato", t("Tomato · A", "टमाटर · A")),
            "02": ("Tomato", t("Tomato · B", "टमाटर · B")),
            "03": ("Tomato", t("Tomato · C", "टमाटर · C")),
            "06": ("Tomato", t("Tomato · D", "टमाटर · D")),
            "16": ("Corn_(maize)", t("Maize · A", "मक्का · A")),
        }
        choice = st.selectbox(t("Field example", "खेत का उदाहरण"), list(samples),
                              format_func=lambda k: samples[k][1], key="example")
        st.caption("[PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) · Singh et al. · CC BY 4.0")
        path = next(SAMPLES.glob(choice + "_*.jpg"), None)
        if not path:
            st.info(t("Example unavailable. Upload a photo.", "उदाहरण उपलब्ध नहीं है। फ़ोटो अपलोड करें।"))
            st.stop()
        return path.read_bytes(), samples[choice][0], True

    crop = st.radio(t("Which crop are you growing?", "आपकी फसल कौन सी है?"),
                    ["other", *CROPS], horizontal=True, key="crop",
                    format_func=lambda c: t(*CROP_NAMES.get(c, ("Other / unsure · Identify", "अन्य / पता नहीं · पहचानें"))))
    if crop == "other":
        if ENCODER.is_file() and IDENTIFICATION.is_file():
            st.caption(t("Centre one vegetable, fruit or leaf in daylight. Covers 32 kinds of produce and 13 leaf types.",
                         "रोशनी में एक सब्ज़ी, फल या पत्ती बीच में रखें। 32 तरह के फल और सब्ज़ियाँ और 13 तरह की पत्तियाँ पहचान सकते हैं।"))
        else:
            st.info(t("Identification unavailable. Choose a crop above to screen a leaf or attach a photo for an officer.",
                      "पहचान उपलब्ध नहीं है। पत्ती जाँचने के लिए ऊपर फसल चुनें या अधिकारी के लिए फ़ोटो जोड़ें।"))
    else:
        st.caption(t("Fill the frame with one leaf in daylight.", "दिन की रोशनी में एक पत्ती पास से दिखाएँ।"))
    st.caption(t("Photos are processed on the Streamlit server.", "फ़ोटो की जाँच Streamlit सर्वर पर होती है।"))
    if source == "camera":
        file = st.camera_input(t("Take a photo", "फ़ोटो लें"), key="photo")
    else:
        file = st.file_uploader(t("Photo · JPG or PNG", "फ़ोटो · JPG या PNG"),
                                type=["jpg", "jpeg", "png"], key="upload", max_upload_size=12)
    return file.getvalue() if file else None, crop, False


def feedback(raw, result, img_id):
    key = f"{img_id}_{result.advice_label}"
    if st.session_state.get("last_feedback") == key:
        st.success(t("Feedback saved.", "प्रतिक्रिया दर्ज की गई।"))
        return
    st.write(t("Does this match what an expert found?", "क्या यह विशेषज्ञ की पहचान से मेल खाता है?"))
    st.caption(t("Optional. Saves the answer, image fingerprint, model result, language and time on this server.",
                 "वैकल्पिक। जवाब, फ़ोटो की डिजिटल पहचान, मॉडल का नतीजा, भाषा और समय सर्वर पर दर्ज होंगे।"))
    yes, no = st.columns(2)
    agreed = yes.button(t("Yes", "हाँ"), key=f"yes_{key}", width="stretch")
    if agreed or no.button(t("No", "नहीं"), key=f"no_{key}", width="stretch"):
        try:
            log_feedback(raw, *result.scores[0], lang, agreed)
        except OSError:
            st.warning(t("Could not save feedback.", "प्रतिक्रिया दर्ज नहीं हो सकी।"))
        else:
            st.session_state.last_feedback = key
            st.rerun()


def explain_match(image, result, image_id):
    label, score = result.scores[0]
    key = (image_id, label, score)
    with st.expander(t("Which parts of the photo affected the score?",
                       "फ़ोटो के किन हिस्सों से स्कोर बदला?")):
        st.write(t("Blur one of 16 areas at a time and recheck the same possible match.",
                   "एक बार में 16 में से एक हिस्से को धुँधला करके उसी अनुमान का स्कोर फिर से जाँचें।"))
        if st.session_state.get("explanation", (None,))[0] != key:
            if not st.button(t("Show score changes", "स्कोर में बदलाव देखें"), key="explain"):
                return
            from explain import tile_scores

            with st.spinner(t("Checking 16 areas…", "16 हिस्सों की जाँच हो रही है…")):
                scores = tile_scores(load_model(), image, label)
                # Keep only the most recent scores in this user's session.
                st.session_state.explanation = (key, scores)
        scores = st.session_state.explanation[1]
        drop = score - min(scores)
        if drop < 0.01:
            st.info(t("No single area lowered the score by a full percentage point.",
                      "किसी एक हिस्से से स्कोर एक प्रतिशत अंक भी नहीं घटा।"))
        else:
            from explain import sensitivity_map

            st.image(sensitivity_map(image, score, scores), width="stretch")
            st.write(t(f"Blurring the outlined area lowered the score from {score:.1%} to {min(scores):.1%}.",
                       f"घेरे वाले हिस्से को धुँधला करने पर स्कोर {score:.1%} से घटकर {min(scores):.1%} हुआ।"))
            st.caption(t("Deeper orange means a larger drop. If the outline is mostly background, try a closer photo.",
                         "गहरा नारंगी रंग बड़ी गिरावट दिखाता है। अगर घेरे में ज़्यादातर पृष्ठभूमि है तो पास से फ़ोटो लें।"))
        st.caption(t("This checks how the model responds to blur. It cannot locate disease or measure damage.",
                     "यह जाँच धुँधलेपन से मॉडल पर असर दिखाती है। इससे बीमारी का स्थान या नुकसान नहीं मापा जा सकता।"))


def identify_photo(image, image_id):
    issue = photo_issue(image)
    label = None
    if issue:
        st.warning(t(*REASONS[issue]))
    elif ENCODER.is_file() and IDENTIFICATION.is_file():
        try:
            if st.session_state.get("identified", (None,))[0] != image_id:
                prediction = load_field_model(IDENTIFICATION).predict(image)
                st.session_state.identified = (image_id, suggest(prediction))
            label = st.session_state.identified[1]
        except (ImportError, OSError, RuntimeError, ValueError):
            st.warning(t("Identification unavailable. Select a crop or download a note.",
                         "पहचान उपलब्ध नहीं है। फसल चुनें या विवरण डाउनलोड करें।"))
        else:
            if not label:
                st.info(t("No clear match. Try a closer photo of one item, or choose a known crop above.",
                          "स्पष्ट पहचान नहीं हुई। एक ही चीज़ की पास से फ़ोटो लें या ऊपर फसल चुनें।"))
    if label:
        name = t(*names(label))
        st.subheader(t(f"Possible match · {name}", f"संभावित पहचान · {name}"))
        st.caption(t("The model may confuse unfamiliar plants with known ones.",
                     "मॉडल अनजान पौधे को किसी जानी हुई फसल जैसा समझ सकता है।"))
        if label in SCREENABLE:
            if st.checkbox(t(f"Yes, this is a {name.lower()}. Check it for disease.",
                             f"हाँ, यह {name} है। रोग की जाँच करें।"), key=f"confirm_{image_id}_{label}"):
                return SCREENABLE[label]
        elif label.startswith("produce/"):
            st.info(t("For disease screening, photograph a leaf from a tomato, potato or maize plant.",
                      "रोग जाँचने के लिए टमाटर, आलू या मक्के के पौधे की पत्ती की फ़ोटो लें।"))
        else:
            st.info(t(*REASONS["unsupported"]))
    st.image(image, width=300)
    reason = issue or ("unsupported" if label and label not in SCREENABLE else "unknown")
    offer_note(image, label or "other", Screening(reason), image_id)
    return None


def show_result(raw, crop, demo):
    try:
        image = read_photo(raw)
    except (ValueError, OSError, Image.DecompressionBombError, SyntaxError):
        st.error(t("Choose a readable JPEG or PNG up to 12 MB and 24 megapixels.",
                   "12 MB और 24 मेगापिक्सेल तक की सही JPEG या PNG फ़ाइल चुनें।"))
        return
    image_id = hashlib.sha256(raw).hexdigest()[:12]
    if crop == "other":
        crop = identify_photo(image, image_id)
        if not crop:
            return
    try:
        with st.spinner(t("Checking the leaf…", "पत्ती की जाँच हो रही है…")):
            result = screen(load_model(), image, crop)
    except (ImportError, OSError, RuntimeError, ValueError):
        st.error(t("Could not run the model. Check the installation and model files.",
                   "मॉडल चल नहीं सका। इंस्टॉलेशन और मॉडल की फ़ाइलें जाँचें।"))
        return
    advice = get_advice(result.advice_label, lang)
    support, disagree = None, False
    observation = ()
    with st.container(border=True):
        photo, finding = st.columns([2, 3])
        with photo:
            st.image(image, width="stretch")
        with finding:
            if result.accepted:
                st.caption(t("POSSIBLE MATCH", "संभावित पहचान"))
                st.subheader(advice["name"])
                score = result.scores[0][1]
                st.progress(score, text=t(f"MobileNet score · {score:.0%}", f"MobileNet स्कोर · {score:.0%}"))
                st.caption(t("Even a high score can be wrong.", "ऊँचा स्कोर भी गलत हो सकता है।"))
            else:
                if result.reason == "weak":
                    crop_name = t(*CROP_NAMES[crop])
                    st.subheader(t(f"{crop_name} · Disease uncertain", f"{crop_name} · रोग की पुष्टि नहीं हुई"))
                else:
                    st.subheader(t("Check again", "दोबारा जाँचें"))
                st.warning(t(*REASONS[result.reason]))
        if result.accepted:
            support, disagree = check_suggestion(image, image_id, result.advice_label)
        if (result.reason == "weak" or disagree) and ENCODER.is_file() and HEAD.is_file():
            try:
                observation = follow_up(image, image_id, crop, load_model(), load_field_model(), lang, t)
            except (ImportError, OSError, ValueError, RuntimeError):
                st.caption(t("Second opinion unavailable. Try another photo.",
                             "दूसरी जाँच उपलब्ध नहीं है। दूसरी फ़ोटो लें।"))
        check_disease = result.accepted and not result.advice_label.endswith("___healthy")
        if (result.reason == "weak" or check_disease) and ENCODER.is_file() and HEAD.is_file():
            agent_panel(image, image_id, crop, observation, load_model, load_field_model, lang, t)
        guidance_label = "_default" if disagree else result.advice_label
        guidance = get_advice(guidance_label, lang)
        st.markdown(t("**What to check next**", "**अब क्या देखें**"))
        for step in guidance["steps"]:
            st.markdown(f"- {step}")
        if guidance.get("needs_expert_review"):
            st.caption(t("Draft guidance awaiting expert review.", "विशेषज्ञ की समीक्षा अभी बाकी है।"))
        voice(guidance_label, lang)
    if result.accepted:
        explain_match(image, result, image_id)
    note_result = result
    if disagree or observation:
        note_result = Screening("disagreement" if disagree else result.reason, observation=observation)
    offer_note(image, crop, note_result, image_id, demo)
    if result.accepted and not demo:
        save_for_review(image, crop, result, t, support)
        feedback(raw, result, image_id)


def offer_note(image, crop, result, image_id, demo=False):
    with st.expander(t("Take a note to an agriculture officer", "कृषि अधिकारी के लिए विवरण बनाएँ")):
        spread = st.selectbox(t("Where do you see changes?", "बदलाव कहाँ दिखे?"), range(len(SPREAD)),
                              format_func=lambda i: t(*SPREAD[i]), key=f"spread_{image_id}")
        st.caption(t("Includes a smaller photo without location tags and a Hindi–English summary. You choose who sees it.",
                     "इसमें बिना स्थान की जानकारी वाली छोटी फ़ोटो और हिन्दी-अंग्रेज़ी विवरण है। इसे आप खुद साझा कर सकते हैं।"))
        st.download_button(t("Download field note", "विवरण डाउनलोड करें"),
                           field_note(image, crop, result, spread, demo),
                           file_name="LeafLens.html", mime="text/html", on_click="ignore")


header, language = st.columns([3, 2], vertical_alignment="center")
header.title("🌿 LeafLens")
lang = language.radio("भाषा / Language", ["hi", "en"], horizontal=True, key="language",
                      format_func={"hi": "हिन्दी", "en": "English"}.get)
mode = st.segmented_control(
    t("Workspace", "कार्य"), ["scan", "desk"], default="scan", required=True,
    format_func={"scan": t("Scan a photo", "फ़ोटो जाँचें"), "desk": t("Review desk", "समीक्षा")}.get,
    label_visibility="collapsed", key="workspace", width="stretch",
)
if mode == "desk":
    review_desk(t, lang)
else:
    st.write(t("Use Other / unsure to identify produce or leaves. Select tomato, potato or maize to screen a leaf for disease.",
               "फल, सब्ज़ी या पत्ती पहचानने के लिए अन्य चुनें। पत्ती में रोग जाँचने के लिए टमाटर, आलू या मक्का चुनें।"))
    raw, crop, demo = photo_input()
    if raw:
        show_result(raw, crop, demo)

st.divider()
st.caption(t("Research prototype · 17 classes across tomato, potato and maize. Field photos can mislead the model. Confirm with a Krishi Vigyan Kendra (KVK) before acting.",
             "शोध का नमूना · टमाटर, आलू और मक्का की 17 श्रेणियाँ। खेत की फ़ोटो पर अनुमान गलत हो सकता है। कोई भी कदम उठाने से पहले कृषि विज्ञान केंद्र से पुष्टि करें।"))
