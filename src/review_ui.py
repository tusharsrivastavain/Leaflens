"""Bilingual Streamlit review desk. Keep personal cases in one session only."""
import base64
from html import escape

import streamlit as st

from field_note import CROP_NAMES
from review import REPLAY, benchmark, load_replay, make_case, rank_cases
from review_packet import blind_packet, choices, display, outcome, read_answers


@st.cache_data
def _demo_data(revision):
    # Only the public PlantDoc replay is shared across sessions.
    return load_replay()


def save_for_review(image, crop, result, t, support=None):
    with st.expander(t("Add to the review desk", "समीक्षा के लिए जोड़ें")):
        st.caption(t("Keep a reduced photo and model scores in this session. Anyone using this session can see them. Close the session or clear the desk to remove them.",
                     "इस सत्र में छोटी फ़ोटो और मॉडल के स्कोर रखें। इस सत्र का उपयोग करने वाला कोई भी व्यक्ति इन्हें देख सकता है। इन्हें हटाने के लिए सत्र बंद करें या सूची खाली करें।"))
        if st.button(t("Add this scan", "जाँच जोड़ें"), key="add_case"):
            cases = st.session_state.setdefault("my_cases", {})
            case = make_case(image, crop, result, field_support=support)
            if case.code in cases:
                st.info(t("This scan is already on the desk.", "यह जाँच पहले से सूची में है।"))
            elif len(cases) >= 45:
                st.warning(t("This session holds up to 45 cases.", "इस सत्र में अधिकतम 45 जाँच रख सकते हैं।"))
            else:
                cases[case.code] = case
                st.success(t(f"Saved · {case.code}. Open Review desk above.",
                             f"जाँच जुड़ी · {case.code}। ऊपर समीक्षा खोलें।"))


def _comparison(cases, budget, include, second, t):
    stats = benchmark(cases, budget, cross_check=second)
    key = "include_crops" if include else "entropy"
    if second:
        key = "second_model_crops" if include else "second_model"
    found = stats[key]
    total = stats["total"]
    st.markdown(t(f"Your selection covers **{found} of {total} mismatches**.",
                  f"चुनी हुई फ़ोटो में **{total} में से {found} अंतर** मिले।"))
    rows = [
        (t("Your queue", "आपकी सूची"), found, "#087555"),
        (t("Lowest score first", "सबसे कम स्कोर पहले"), stats["lowest_score"], "#53718a"),
        (t("Random average", "यादृच्छिक चयन का औसत"), stats["random_expected"], "#8b7758"),
    ]
    if second:
        rows.insert(1, (t("Uncertainty alone", "केवल अनिश्चितता"), stats["entropy"], "#6e689c"))
    bars = []
    for label, value, color in rows:
        width = 100 * value / max(1, min(total, budget))
        bars.append(f"""
        <div style="display:grid;grid-template-columns: minmax(6rem,34%) 1fr 2.6rem;
                    align-items:center;gap:8px;font-size:14px;margin:8px 0">
          <span>{escape(label)}</span>
          <div style="background:#e3ebe6;border-radius:4px">
            <div style="width:{width}%;background:{color};height:12px;border-radius:4px"></div>
          </div>
          <b style="text-align:right">{value if isinstance(value, int) else f'{value:.2f}'}</b>
        </div>""")
    st.html("".join(bars))
    st.caption(t("A mismatch means the model and PlantDoc labels differ. Only an independent review can assess the cause. The random average is an expected count.",
                 "अंतर का अर्थ है कि मॉडल और PlantDoc के नाम अलग हैं। जाँच के लिए चुने जाने से गलती की पुष्टि नहीं होती। अंतिम पंक्ति में अपेक्षित औसत है।"))


def _preview(selected, t):
    counts = [f"{t(*names)} {sum(c.crop == crop for c in selected)}" for crop, names in CROP_NAMES.items()]
    st.markdown("**" + " &nbsp; · &nbsp; ".join(counts) + "**")
    cards = []
    for i, case in enumerate(selected[:5], 1):
        src = base64.b64encode(case.photo).decode("ascii")
        name = escape(t(*CROP_NAMES[case.crop]))
        cards.append(f"""
        <figure style="margin:0;flex:1;max-width:180px;min-width:0">
          <img style="width:100%;aspect-ratio:1.25;object-fit:cover;border-radius:10px"
               alt="{i} {name}" src="data:image/jpeg;base64,{src}">
          <figcaption style="font-size:13px;font-weight:600;margin-top:4px">{i} · {name}</figcaption>
        </figure>""")
    st.html('<div style="display:flex;gap:8px">' + "".join(cards) + '</div>')
    if len(selected) > 5:
        st.caption(t("Showing the first five. Inspect any selected case below.",
                     "पहली पाँच फ़ोटो दिखाई गई हैं। नीचे किसी भी चुनी हुई जाँच को खोलें।"))


def _handoff(selected, cases, demo, answers, t):
    with st.expander(t("Send for independent review offline", "ऑफ़लाइन स्वतंत्र राय लें")):
        st.write(t("Download the selected photos as one file. The reviewer opens it in a browser, picks an assessment for each photo and saves a small JSON file. Bring that file back to this session.",
                   "चुनी हुई फ़ोटो एक फ़ाइल में डाउनलोड करें। समीक्षक इसे ब्राउज़र में खोलकर अपनी राय चुनें और छोटी JSON फ़ाइल सेव करें। उसे इसी सत्र में वापस लाएँ।"))
        st.caption(t("The form excludes scores, rankings, model answers and original filenames. Share photos only with permission. Nothing is sent automatically.",
                     "फ़ॉर्म में स्कोर, क्रम, मॉडल के जवाब और मूल फ़ाइल नाम नहीं हैं। फ़ोटो अनुमति लेकर ही साझा करें। कुछ भी अपने आप नहीं भेजा जाता।"))
        st.download_button(t("Download blind review form", "स्वतंत्र समीक्षा फ़ॉर्म डाउनलोड करें"),
                           blind_packet(selected, demo), file_name="LeafLens-review.html",
                           mime="text/html", on_click="ignore", type="primary")
        with st.form(f"import_{demo}", clear_on_submit=True):
            file = st.file_uploader(t("Return answers here", "जवाब यहाँ अपलोड करें"),
                                    type=["json"], max_upload_size=1)
            confirmed = st.form_submit_button(t("Import answers", "जवाब जोड़ें"))
        if confirmed and file:
            try:
                returned = read_answers(file.getvalue(), cases, demo)
            except ValueError:
                st.error(t("Use the answers file for this set of cases.", "इसी सूची के जवाब वाली फ़ाइल चुनें।"))
            else:
                if any(k in answers and answers[k] != v for k, v in returned.items()):
                    st.warning(t("Conflicting answers. No changes made. Clear the earlier answers to start again.",
                                 "पुराने जवाब अलग हैं। कोई बदलाव नहीं हुआ। फिर से शुरू करने के लिए पुराने जवाब हटाएँ।"))
                else:
                    answers.update(returned)
                    st.success(t(f"Imported {len(returned)} answers.", f"{len(returned)} जवाब जुड़े।"))


def _inspect(selected, demo, answers, t, lang):
    st.subheader(t("Inspect a case", "एक जाँच देखें"))
    by_code = {c.code: c for c in selected}
    names = {c.code: f"{i} · {t(*CROP_NAMES[c.crop])} · {c.code}" for i, c in enumerate(selected, 1)}
    if st.session_state.get(f"inspect_{demo}") not in by_code:
        st.session_state.pop(f"inspect_{demo}", None)
    code = st.selectbox(t("Review order", "जाँच का क्रम"), list(by_code), format_func=names.get,
                        key=f"inspect_{demo}")
    case = by_code[code]
    st.image(case.photo, width="stretch")
    if code not in answers:
        answer = st.selectbox(t("What do you see?", "आपको क्या दिख रहा है?"), choices(case.crop),
                              index=None, placeholder=t("Choose your assessment", "अपनी राय चुनें"),
                              format_func=lambda key: display(key, lang), key=f"opinion_{demo}_{code}")
        if st.button(t("Record and compare", "दर्ज करें और मिलाएँ"), disabled=not answer):
            answers[code] = answer
            st.rerun()
    reveal = demo and st.toggle(t("Reveal model and dataset labels", "मॉडल और डेटासेट के नाम दिखाएँ"),
                                key=f"reveal_{code}")
    if code in answers or reveal:
        st.write(t("Model", "मॉडल"), " · ", display(case.winner, lang), f"({case.confidence:.1%})")
        if case.field_support is not None:
            st.write(t("Second model score for this suggestion", "इस अनुमान के लिए दूसरे मॉडल का स्कोर"),
                     f" · {case.field_support:.1%}")
        if demo:
            st.write("PlantDoc · ", display(case.reference, lang))
        if code in answers:
            st.write(t("Review", "समीक्षा"), " · ", display(answers[code], lang))
        st.caption(t(f"Uncertainty across 17 classes · {case.entropy:.2f} bits",
                     f"17 श्रेणियों में अनिश्चितता · {case.entropy:.2f} बिट"))


def _report(cases, answers, t, lang):
    if not answers:
        return
    status = {
        "follow_up": t("Needs more evidence", "और जानकारी चाहिए"),
        "agree": t("Same answer", "एक ही जवाब"),
        "disagree": t("Different answers", "अलग जवाब"),
    }
    st.subheader(t("Returned assessments", "मिली हुई राय"))
    st.caption(t("All responses in this set. Reviewer identity is unverified. Confirm disagreements in person. Responses never retrain the model.",
                 "इस सूची की सभी राय। समीक्षक की पहचान सत्यापित नहीं है। अलग जवाबों की व्यक्तिगत पुष्टि करें। मॉडल इन जवाबों से नहीं सीखता।"))
    st.dataframe([{
        t("Case", "कोड"): c.code,
        t("Status", "स्थिति"): status[outcome(c, answers[c.code])],
        t("Review", "राय"): display(answers[c.code], lang),
        t("Model", "मॉडल"): display(c.winner, lang),
    } for c in cases if c.code in answers], hide_index=True, width="stretch")
    if st.button(t("Clear assessments", "राय हटाएँ")):
        answers.clear()
        st.rerun()


def review_desk(t, lang):
    personal = st.session_state.get("my_cases", {})
    st.subheader(t("Which suggestions deserve a second look?", "किन अनुमानों की दोबारा जाँच करें?"))
    demo = st.radio(t("Case source", "जाँच का स्रोत"), ["demo", "live"], horizontal=True,
                    format_func=lambda x: t("PlantDoc replay", "PlantDoc उदाहरण") if x == "demo" else
                    t(f"My scans ({len(personal)})", f"मेरी जाँच ({len(personal)})"),
                    index=int(bool(personal)), key="desk_source") == "demo"
    if demo:
        files = (REPLAY / "manifest.json", REPLAY / "field_support.json")
        cases, screened = _demo_data(tuple(f.stat().st_mtime_ns if f.exists() else None for f in files))
        shown = len(cases)
        cases = [c for c in cases if c.photo]
        st.caption(t(f"{screened} photos · {shown} suggestions · {len(cases)} in this exercise. We left out one labelled slide and five stock images.",
                     f"{screened} फ़ोटो · {shown} अनुमान · इस अभ्यास में {len(cases)} शामिल हैं। एक स्लाइड और पाँच स्टॉक चित्र हटाए गए हैं।"))
    else:
        cases = list(personal.values())
        if not cases:
            st.info(t("Scan your own leaf first. Under a possible match, select Add to the review desk.",
                      "पहले अपनी पत्ती जाँचें। संभावित पहचान के नीचे ‘समीक्षा के लिए जोड़ें’ चुनें।"))
            return
        st.caption(t("Keep this session open until the reviewer returns. Photos and replies are temporary.",
                     "राय मिलने तक यह सत्र खुला रखें। फ़ोटो और जवाब अस्थायी हैं।"))
    answers = st.session_state.setdefault("demo_answers" if demo else "live_answers", {})
    n = len(cases)
    budget = st.slider(t("How many can the officer check?", "अधिकारी कितनी जाँच कर सकते हैं?"),
                       1, n, min(5, n), key=f"budget_{demo}_{n}") if n > 1 else 1
    can_compare = all(c.field_support is not None for c in cases)
    second = False
    if can_compare and n > 1:
        second = st.toggle(t("Check with a second model", "दूसरे मॉडल से जाँचें"), key=f"second_{demo}")
        if second:
            st.caption(t("Review the suggestions that DINOv2 supports least. A low score calls for a second look.",
                         "जिन अनुमानों को DINOv2 ने सबसे कम स्कोर दिया है, उनकी जाँच पहले करें।"))
    elif not can_compare and n > 1:
        st.caption(t("Using uncertainty because at least one scan has no second-model score.",
                     "कम से कम एक जाँच में दूसरे मॉडल का स्कोर नहीं है। इसलिए अनिश्चितता से क्रम तय हुआ।"))
    include = st.toggle(t("Give each crop a turn first", "पहले हर फसल को एक मौका दें"),
                        key=f"include_{demo}", disabled=n == 1)
    selected = rank_cases(cases, include, second)[:budget]
    with st.container(border=True):
        _preview(selected, t)
        if demo:
            _comparison(cases, budget, include, second, t)
    with st.expander(t("How the queue works", "क्रम कैसे तय होता है")):
        st.write(t("By default we rank the most spread-out MobileNet scores first using Shannon entropy. The second model option instead ranks the weakest DINOv2 scores for the MobileNet suggestion first. The crop option gives the first available slot to each crop in priority order. Both models used PlantDoc training data and can share mistakes.",
                   "सामान्य क्रम में MobileNet के सबसे बँटे हुए स्कोर पहले आते हैं। इसे शैनन एन्ट्रॉपी कहते हैं। दूसरा विकल्प MobileNet के अनुमान पर DINOv2 के सबसे कम स्कोर को पहले रखता है। फसल वाले विकल्प में क्रम से हर फसल को पहले एक मौका मिलता है। दोनों मॉडल ने PlantDoc से सीखा है और समान गलतियाँ कर सकते हैं।"))
        if demo:
            st.write(t("This replay uses stored outputs from the shipped model and assumes the crop is known. We explored the ranking on this set. Test on new farms before relying on it.",
                       "इस उदाहरण में सहेजे गए मॉडल स्कोर और सही फसल का उपयोग हुआ है। हमने इसी सेट पर क्रम का परीक्षण किया। उपयोग से पहले नए खेतों पर जाँच आवश्यक है।"))
            st.caption("[PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) · Singh et al. · CC BY 4.0 · Resized")
    _handoff(selected, cases, demo, answers, t)
    _report(cases, answers, t, lang)
    _inspect(selected, demo, answers, t, lang)
    if not demo and st.button(t("Remove all my scans and answers", "मेरी सारी जाँच और राय हटाएँ")):
        personal.clear()
        answers.clear()
        st.rerun()
