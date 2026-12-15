import os
import tempfile

import librosa
import numpy as np
import soundfile as sf

try:
    from gtts import gTTS
except ImportError:
    raise SystemExit("gTTS is not installed. Run: python -m pip install gTTS")

SR = 16000
PAUSE_S = 1.0
OUT_DIR = os.path.join("data", "fresh")

SCRIPTS = {
    "en": [
        "The accused pleaded not guilty and the court fixed the trial for the first week of December.",
        "The witness identified the signature on the sale deed during cross-examination.",
        "The petitioner seeks a stay order against the notice issued by the municipal corporation.",
        "The judge granted interim bail subject to a surety of fifty thousand rupees.",
        "The advocate requested an adjournment because the key witness was unwell.",
        "The court directed the police to file a final report within sixty days.",
        "The counsel for the respondent objected and the objection was sustained.",
        "The magistrate remanded the accused to judicial custody until the next hearing.",
    ],
    "ta": [
        "நீதிபதி வழக்கை அடுத்த மாதம் பத்தாம் தேதிக்கு ஒத்திவைத்தார்",
        "அரசு தரப்பு வழக்கறிஞர் குற்றப்பத்திரிகையை நீதிமன்றத்தில் சமர்ப்பித்தார்",
        "குறுக்கு விசாரணையில் சாட்சி தனது முந்தைய வாக்குமூலத்தை மறுத்தார்",
        "குற்றம் சாட்டப்பட்டவருக்கு நீதிபதி நிபந்தனை ஜாமீன் வழங்கினார்",
        "நீதிமன்றம் அந்த மனுவைத் தள்ளுபடி செய்தது",
        "சாட்சி நீதிமன்றத்தில் சத்தியப் பிரமாணம் எடுத்துக்கொண்டார்",
        "வழக்கின் அடுத்த விசாரணை திங்கட்கிழமை நடைபெறும்",
        "மேல்முறையீட்டு மனுவை உயர் நீதிமன்றம் விசாரித்தது",
    ],
}
TLD = {"en": "co.in", "ta": "com"}   # Indian-English voice for English

os.makedirs(OUT_DIR, exist_ok=True)
pause = np.zeros(int(PAUSE_S * SR), dtype=np.float32)

for lang, sentences in SCRIPTS.items():
    parts = []
    for i, text in enumerate(sentences, start=1):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        tmp.close()
        try:
            gTTS(text=text, lang=lang, tld=TLD[lang]).save(tmp.name)
            y, _ = librosa.load(tmp.name, sr=SR, mono=True)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"[{lang}] sentence {i} failed ({exc}). "
                             "gTTS needs an internet connection.")
        finally:
            if os.path.exists(tmp.name):
                os.remove(tmp.name)
        y, _ = librosa.effects.trim(y, top_db=35)
        parts += [y.astype(np.float32), pause]
        print(f"[{lang}] sentence {i}/{len(sentences)} done")

    audio = np.concatenate(parts)
    out = os.path.join(OUT_DIR, f"fresh_{lang}.wav")
    sf.write(out, audio, SR)
    print(f"[{lang}] wrote {out}  ({len(audio) / SR:.0f} s)\n")