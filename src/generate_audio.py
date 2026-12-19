"""Pre-generate Hindi/English voice files for every class with advice.

Run once while online. The app then plays these cached MP3s, so the
voice output keeps working with no internet at the demo.

Usage:
    python src/generate_audio.py
"""
import hashlib
from pathlib import Path

from advice import _ADVICE, spoken_text

AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"


def audio_path(label, lang):
    digest = hashlib.md5(f"{label}|{lang}".encode()).hexdigest()[:10]
    return AUDIO_DIR / f"{digest}_{lang}.mp3"


def main():
    from gtts import gTTS

    AUDIO_DIR.mkdir(exist_ok=True)
    for label in _ADVICE:
        for lang in ("hi", "en"):
            path = audio_path(label, lang)
            if path.exists():
                continue
            text = spoken_text(label, lang)
            gTTS(text=text, lang=lang).save(str(path))
            print("wrote", path.name, "for", label, lang)


if __name__ == "__main__":
    main()
