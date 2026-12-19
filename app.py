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
from generate_audio import audio_path  # noqa: E402
from infer import LeafClassifier  # noqa: E402

CONFIDENCE_THRESHOLD = 0.60
FEEDBACK_LOG = Path(__file__).parent / "data" / "feedback_log.csv"

st.set_page_config(page_title="LeafLens", page_icon="🍃", layout="centered")


@st.cache_resource
def load_model():
    return LeafClassifier()


def speak(label, lang):
    """Return MP3 bytes: cached file if present, otherwise gTTS (needs internet)."""
    cached = audio_path(label, lang)
    if cached.exists():
        return cached.read_bytes()
    try:
        from gtts import gTTS

        buf = io.BytesIO()
        gTTS(text=spoken_text(label, lang), lang=lang).write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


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


st.title("🍃 LeafLens")
st.caption(
    "Photograph a crop leaf and get the likely disease and what to do next, "
    "in Hindi or English, with voice."
)

lang_label = st.radio("भाषा / Language", ["हिन्दी", "English"], horizontal=True)
lang = "hi" if lang_label == "हिन्दी" else "en"

source = st.radio("Photo source", ["Camera", "Upload"], horizontal=True)
file = (
    st.camera_input("Take a photo of one leaf")
    if source == "Camera"
    else st.file_uploader("Choose a leaf photo", type=["jpg", "jpeg", "png"])
)

if file is not None:
    raw_bytes = file.getvalue()
    image = Image.open(io.BytesIO(raw_bytes))
    st.image(image, width="stretch")

    try:
        clf = load_model()
    except Exception as e:
        st.error(f"Model not found. Train and export it first (see README). Details: {e}")
        st.stop()

    results = clf.predict(image, top_k=3)
    top_label, top_conf = results[0]
    raw_top_label = top_label

    if top_conf < CONFIDENCE_THRESHOLD:
        st.warning(
            "मुझे पक्का भरोसा नहीं है। कृपया दिन की रोशनी में एक पत्ती की पास से साफ़ फ़ोटो लें।"
            if lang == "hi"
            else "I'm not confident about this one. Please retake a clear, close-up photo "
                 "of a single leaf in daylight."
        )
        top_label = "_default"

    advice = get_advice(top_label, lang)
    st.subheader(advice["name"])
    if top_label != "_default":
        st.progress(min(top_conf, 1.0), text=f"Confidence: {top_conf:.0%}")
    for step in advice["steps"]:
        st.markdown(f"- {step}")
    if advice.get("needs_expert_review"):
        st.caption(
            "नोट: यह प्रारंभिक सलाह है — कृषि विशेषज्ञ की समीक्षा बाकी है।"
            if lang == "hi"
            else "Note: Draft guidance — pending agricultural expert review."
        )

    audio = speak(top_label, lang)
    if audio:
        st.audio(audio, format="audio/mp3")
    else:
        st.info("Voice output unavailable (no cached audio and no internet).")

    with st.expander("Other possibilities"):
        for label, p in results:
            st.write(f"{p:.0%} - {label.replace('___', ' - ').replace('_', ' ')}")

    # Optional lightweight feedback logging to local CSV
    fb_prompt = "क्या यह पहचान सही थी?" if lang == "hi" else "Did we get it right?"
    st.write(f"**{fb_prompt}**")
    col1, col2 = st.columns(2)
    img_id = hashlib.sha256(raw_bytes).hexdigest()[:8]
    with col1:
        if st.button("👍 Yes" if lang == "en" else "👍 हाँ", key=f"fb_yes_{img_id}"):
            log_feedback(raw_bytes, raw_top_label, top_conf, lang, True)
            st.success("Thanks — feedback logged locally." if lang == "en" else "धन्यवाद — फ़ीडबैक सेव हो गया।")
    with col2:
        if st.button("👎 No" if lang == "en" else "👎 नहीं", key=f"fb_no_{img_id}"):
            log_feedback(raw_bytes, raw_top_label, top_conf, lang, False)
            st.info("Thanks — we'll use this to improve." if lang == "en" else "धन्यवाद — इससे मॉडल सुधारने में मदद मिलेगी।")

st.divider()
st.caption(
    "**Known limits:** Trained on plain-background PlantVillage images (tomato, potato, maize only); "
    "accuracy drops on cluttered real-field photos and other crops."
    if lang == "en"
    else "**ज्ञात सीमाएँ:** सादे बैकग्राउंड वाली PlantVillage फ़ोटो (केवल टमाटर, आलू, मक्का) पर प्रशिक्षित; "
         "असली खेत की फ़ोटो और अन्य फसलों पर सटीकता कम हो सकती है।"
)
st.caption(
    "LeafLens is a decision-support tool, not a replacement for expert advice. "
    "Confirm with your local Krishi Vigyan Kendra before applying any treatment."
)
