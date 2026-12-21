"""Render a second opinion without promoting uncertain predictions to diagnoses."""
import streamlit as st

from advice import get_advice
from second_look import SIGNS, investigate


def follow_up(image, image_id, crop, mobile, field, lang, t):
    key = (image_id, crop)
    if st.session_state.get("follow_up", (None,))[0] != key:
        with st.spinner(t("Comparing the whole leaf and two close-ups…", "पत्ती और दो हिस्सों की तुलना हो रही है…")):
            st.session_state.follow_up = key, investigate(image, crop, mobile, field)
    report = st.session_state.follow_up[1]
    if not report:
        return ()

    def name(label):
        return get_advice(label, lang)["name"].split(" - ")[-1]

    st.subheader(t("Conditions to check", "किन रोगों की जाँच करें"))
    st.write(" · ".join(name(label) for label in report.leads))
    if report.consistent:
        st.caption(t("Both models chose the same condition in all three views. Confirm with an officer.",
                     "दोनों मॉडल ने तीनों दृश्यों में एक ही रोग चुना। अधिकारी से पुष्टि करें।"))
    else:
        st.caption(t("The evidence is inconclusive. Other causes are possible. Do not choose a treatment from this list.",
                     "पहचान पक्की नहीं है। दूसरे कारण भी हो सकते हैं। इस सूची के आधार पर उपचार न चुनें।"))
    with st.expander(t("Compare model results", "मॉडल के नतीजे देखें")):
        st.caption(t("Each row shows the top choice and model score. Close-ups come from the same photo. Scores are not disease probabilities.",
                     "हर पंक्ति में पहला अनुमान और स्कोर है। सभी दृश्य एक ही फ़ोटो से हैं। स्कोर रोग की संभावना नहीं है।"))
        st.table([{t("View", "दृश्य"): t("Full photo", "पूरी फ़ोटो") if not i else t(f"Detail {i}", f"हिस्सा {i}"),
                   "MobileNet": f"{name(a[0])} · {a[1]:.0%}", "DINOv2": f"{name(b[0])} · {b[1]:.0%}"}
                  for i, (a, b) in enumerate(report.pairs)])
    signs = {label: SIGNS[label.partition("___")[2]] for label in report.leads
             if label.partition("___")[2] in SIGNS}
    if not signs:
        return ()
    choice = st.radio(t("Which sign can you see on the plant?", "पौधे पर कौन सा लक्षण दिख रहा है?"),
                      ["unsure", *signs], key=f"sign_{image_id}_{crop}",
                      format_func=lambda label: t("Unsure / none of these", "पता नहीं / इनमें से कोई नहीं")
                      if label == "unsure" else t(*signs[label][:2]))
    if choice == "unsure":
        return ()
    en, hi, page = signs[choice]
    st.info(t(f"This sign is consistent with {name(choice)}. It cannot confirm the cause. Include a close-up of the sign when asking for help.",
              f"यह लक्षण {name(choice)} से मेल खाता है। इससे पुष्टि नहीं होती। सलाह लेते समय लक्षण की नज़दीकी फ़ोटो भी दिखाएँ।"))
    st.markdown(f"[University of Minnesota Extension · {name(choice)}](https://extension.umn.edu/disease-management/{page})")
    return en, hi
