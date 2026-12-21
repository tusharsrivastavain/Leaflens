"""Pre-generate Hindi/English voice files for every class with advice.

Run once while online. The app then plays these cached MP3s, so the
voice output keeps working with no internet at the demo.

Usage:
    python src/generate_audio.py
"""
import hashlib
import json
from pathlib import Path

from advice import spoken_text

AUDIO_DIR = Path(__file__).resolve().parent.parent / "audio"


def audio_path(label, lang):
    digest = hashlib.sha256(f"{lang}|{spoken_text(label, lang)}".encode()).hexdigest()[:16]
    name = f"{digest}_{lang}.mp3"
    bundled = AUDIO_DIR.parent / "data" / "guidance" / name
    return bundled if bundled.is_file() else AUDIO_DIR / name


def main():
    from gtts import gTTS

    AUDIO_DIR.mkdir(exist_ok=True)
    labels = json.loads((AUDIO_DIR.parent / "models" / "labels.json").read_text())
    for label in ["_default", *labels]:
        for lang in ("hi", "en"):
            path = audio_path(label, lang)
            if path.exists() and path.stat().st_size:
                continue
            text = spoken_text(label, lang)
            audio = b"".join(gTTS(text=text, lang=lang, timeout=10).stream())
            if not audio:
                raise RuntimeError(f"No speech returned for {label} ({lang})")
            path.write_bytes(audio)
            print("wrote", path.name, "for", label, lang)


if __name__ == "__main__":
    main()
