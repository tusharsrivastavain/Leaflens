"""Bilingual names for the identification model's closed set of labels."""
from field_model import MIN_SCORE

SCREENABLE = {"leaf/tomato": "Tomato", "leaf/potato": "Potato", "leaf/corn": "Corn_(maize)"}
HINDI = {
    "apple": "सेब", "banana": "केला", "beetroot": "चुकंदर", "bell pepper": "शिमला मिर्च",
    "blueberry": "ब्लूबेरी", "cabbage": "पत्तागोभी", "carrot": "गाजर", "cauliflower": "फूलगोभी",
    "cherry": "चेरी", "chilli pepper": "मिर्च", "corn": "मक्का", "cucumber": "खीरा",
    "eggplant": "बैंगन", "garlic": "लहसुन", "ginger": "अदरक", "grapes": "अंगूर", "kiwi": "कीवी",
    "lemon": "नींबू", "lettuce": "सलाद पत्ता", "mango": "आम", "onion": "प्याज़", "orange": "संतरा",
    "peach": "आड़ू", "pear": "नाशपाती", "peas": "मटर", "pineapple": "अनानास", "pomegranate": "अनार",
    "potato": "आलू", "radish": "मूली", "raspberry": "रसभरी", "soy beans": "सोयाबीन",
    "spinach": "पालक", "squash": "स्क्वैश", "strawberry": "स्ट्रॉबेरी", "sweet potato": "शकरकंद",
    "tomato": "टमाटर", "turnip": "शलजम", "watermelon": "तरबूज़",
}


def names(label):
    kind, _, name = label.partition("/")
    if kind == "leaf":
        return ("Maize" if name == "corn" else name.capitalize()) + " leaf", HINDI[name] + " की पत्ती"
    return name.capitalize(), HINDI[name]


def suggest(predictions):
    label, score = predictions[0]
    if MIN_SCORE <= score <= 1:
        return label
    return None
