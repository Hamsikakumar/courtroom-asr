import os

import librosa
import numpy as np
import soundfile as sf

SR = 16000
PAUSE_S = 1.0
EXTS = ("wav", "mp3", "flac", "ogg", "m4a")

# which of your recorded sentences go into each demo file, in this order
PLANS = {
    "en": [1, 2, 3, 8, 12, 16],
    "ta": [9, 2, 13, 14, 4, 19],
}


def find_audio(folder, idx):
    for ext in EXTS:
        path = os.path.join(folder, f"{idx:02d}.{ext}")
        if os.path.exists(path):
            return path
    return None


for lang, ids in PLANS.items():
    folder = os.path.join("data", "courtroom", lang)
    sent_path = os.path.join("data", "courtroom", f"{lang}_sentences.txt")
    sentences = []
    if os.path.exists(sent_path):
        with open(sent_path, encoding="utf-8") as f:
            sentences = [line.strip() for line in f if line.strip()]

    pause = np.zeros(int(PAUSE_S * SR), dtype=np.float32)
    parts, used = [], []
    for idx in ids:
        path = find_audio(folder, idx)
        if path is None:
            print(f"[{lang}] {idx:02d}: no audio file found, skipping")
            continue
        y, _ = librosa.load(path, sr=SR, mono=True)
        y, _ = librosa.effects.trim(y, top_db=35)   # cut each recording's own silence
        parts += [y.astype(np.float32), pause]
        used.append(idx)

    if not parts:
        print(f"[{lang}] nothing to write")
        continue

    audio = np.concatenate(parts)
    out = os.path.join(folder, "demo_hearing.wav")
    sf.write(out, audio, SR)
    print(f"\n[{lang}] wrote {out}  ({len(audio) / SR:.0f} s)")
    print("Sentences in this file, in order:")
    for idx in used:
        text = sentences[idx - 1] if idx - 1 < len(sentences) else "(text not found)"
        print(f"  {idx:02d}: {text}")