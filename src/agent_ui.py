"""Session-scoped local review. Generated text never becomes treatment advice."""
import subprocess

import streamlit as st

from advice import get_advice
from agent_runtime import backend, agent_model, has_room
from leaf_agents import NEXT, PATTERNS, REGIONS, reference, region_view, review_leaf
from second_look import investigate


def agent_panel(image, image_id, crop, observation, load_mobile, load_field, lang, t):
    provider = backend()
    if not provider:
        st.caption(t("Optional AI agents are unavailable on this server. The standard scan remains active.",
                     "इस सर्वर पर अतिरिक्त एआई एजेंट उपलब्ध नहीं हैं। सामान्य जाँच चालू है।"))
        return
    key = (image_id, crop, observation, provider)
    cached = st.session_state.get("agent_review")
    if cached and cached[0] == key:
        render(cached[1], image, lang, t)
        return
    if not has_room():
        st.caption(t("The server has too little free memory for agent review. The standard scan still works.",
                     "एजेंट समीक्षा के लिए सर्वर में खाली मेमोरी कम है। सामान्य जाँच उपलब्ध है।"))
        return
    st.caption(t("Four agents share one vision model to inspect the photo and suggest the next check.",
                 "चार एजेंट एक ही मॉडल से फ़ोटो की समीक्षा करके अगली जाँच सुझाते हैं।"))
    st.caption(t("The photo stays on the app server. CPU review may take a minute.",
                 "फ़ोटो ऐप सर्वर पर रहती है। समीक्षा में एक मिनट लग सकता है।"))
    clicked = st.button(t("Run AI agents", "एआई एजेंट चलाएँ"), key=f"agents_{image_id}_{crop}",
                        type="primary")
    if not clicked:
        return
    try:
        with st.spinner(t("Inspecting the photo and checking local references…",
                          "फ़ोटो और स्थानीय संदर्भों की जाँच हो रही है…")):
            previous = st.session_state.get("follow_up")
            if previous and previous[0] == (image_id, crop):
                report = previous[1]
            else:
                report = investigate(image, crop, load_mobile(), load_field())
            if not report:
                st.info(t("No shared crop or disease lead to review. Try another leaf photo.",
                          "फसल या रोग का स्पष्ट संकेत नहीं मिला। पत्ती की दूसरी फ़ोटो लें।"))
                return
            with agent_model(provider) as model:
                review = review_leaf(model, image, crop, report, observation)
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        st.warning(t("Agent review could not finish. Your original scan is still available. Try again later.",
                     "एजेंट की समीक्षा पूरी नहीं हुई। मूल जाँच उपलब्ध है। बाद में फिर कोशिश करें।"))
        return
    if review:
        st.session_state.agent_review = key, review
        render(review, image, lang, t)


def render(review, image, lang, t):
    def name(label):
        return get_advice(label, lang)["name"].split(" - ")[-1]

    st.subheader(t("AI agent review", "एआई एजेंट समीक्षा"))
    if review.priority:
        st.write(t("**Check first**", "**पहले जाँचें**") + " · " + name(review.priority))
        st.write(reference(review.priority, lang)[0])
    elif review.status == "retake":
        st.write(t("The vision agent could not see enough detail to compare conditions.",
                   "रोगों की तुलना करने के लिए पर्याप्त जानकारी नहीं मिली।"))
    else:
        st.write(t("The agents could not narrow the list to one condition.",
                   "एजेंट किसी एक रोग को प्राथमिकता नहीं दे सके।"))
    st.info(t(*NEXT[review.next_step]))
    st.caption(t("These are inspection prompts. Ask an officer to confirm the cause before acting.",
                 "ये केवल जाँच के सुझाव हैं। कोई भी कदम उठाने से पहले अधिकारी से पुष्टि कराएँ।"))
    with st.expander(t("See what the agents checked", "एजेंट ने क्या जाँचा")):
        st.write(t("**Vision**", "**दृश्य**") + " · " + t(*PATTERNS[review.pattern]))
        if review.region != "full":
            st.image(region_view(image, review.region), width=200,
                     caption=t(*REGIONS[review.region]) + " · " + t(*PATTERNS[review.detail]))
        if review.references:
            st.write(t("**Local references**", "**स्थानीय संदर्भ**"))
            for label in review.references:
                sign, url = reference(label, lang)
                source = f"[UMN Extension]({url})" if url else t("LeafLens draft", "LeafLens मसौदा")
                st.markdown(f"- **{name(label)}** · {sign} · {source}")
            st.caption(t("The comparison and verification agents use the same model. Their agreement is not independent confirmation.",
                         "तुलना और सत्यापन के लिए एक ही मॉडल है। सहमति स्वतंत्र पुष्टि नहीं है।"))
