import io
import os
import unicodedata
from difflib import SequenceMatcher

import joblib
import librosa
import numpy as np
import soundfile as sf

SR = 16000
MODEL_SIZE = "small"
MAX_CHUNK_S = 15.0
MIN_ENTRY_LEN = 4


# ---------- text ----------
def normalize(text):
    """Same normalization as the experiments."""
    text = text.lower()
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] not in ("P", "S"))
    return " ".join(text.split())


def compact(text):
    return text.replace(" ", "")


# ---------- audio ----------
def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def split_audio(y, top_db=30, gap_merge_s=0.6, max_len_s=MAX_CHUNK_S,
                min_len_s=0.5, pad_s=0.2):
    """Cut long audio into utterance-sized chunks (<= max_len_s) at pauses.
    Returns a list of (start_sample, end_sample)."""
    intervals = librosa.effects.split(y, top_db=top_db)
    if len(intervals) == 0:
        return []

    # 1) merge speech intervals separated by very short gaps
    merged = [[int(intervals[0][0]), int(intervals[0][1])]]
    for s, e in intervals[1:]:
        if (s - merged[-1][1]) / SR <= gap_merge_s:
            merged[-1][1] = int(e)
        else:
            merged.append([int(s), int(e)])

    # 2) hard-split any single stretch that is longer than max_len_s
    max_len = int(max_len_s * SR)
    pieces = []
    for s, e in merged:
        while e - s > max_len:
            pieces.append([s, s + max_len])
            s += max_len
        pieces.append([s, e])

    # 3) pack neighbouring pieces into chunks of at most max_len_s
    chunks, cur = [], None
    for s, e in pieces:
        if cur is None:
            cur = [s, e]
        elif e - cur[0] <= max_len:
            cur[1] = e
        else:
            chunks.append(cur)
            cur = [s, e]
    if cur is not None:
        chunks.append(cur)

    pad = int(pad_s * SR)
    out = []
    for s, e in chunks:
        if (e - s) / SR < min_len_s:
            continue
        out.append((max(0, s - pad), min(len(y), e + pad)))
    return out


def wav_bytes(clip):
    buf = io.BytesIO()
    sf.write(buf, clip, SR, format="WAV")
    return buf.getvalue()


# ---------- ASR ----------
def load_whisper():
    from faster_whisper import WhisperModel
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe_chunk(model, audio, lang):
    """Same decoding settings as the experiments."""
    segments, _ = model.transcribe(
        audio, language=lang, beam_size=5, temperature=0.0, vad_filter=False
    )
    segments = list(segments)
    text = " ".join(s.text.strip() for s in segments)
    return segments, text


def chunk_features(segments, text, duration_s):
    """Reference-free features, identical to the ones used to train the detector."""
    hyp_words = len(normalize(text).split())
    if segments:
        feats = dict(
            mean_avg_logprob=float(np.mean([s.avg_logprob for s in segments])),
            min_avg_logprob=float(np.min([s.avg_logprob for s in segments])),
            max_no_speech_prob=float(np.max([s.no_speech_prob for s in segments])),
            max_compression_ratio=float(np.max([s.compression_ratio for s in segments])),
            n_segments=len(segments),
        )
    else:  # empty output counts as a total miss, as in the experiments
        feats = dict(mean_avg_logprob=-5.0, min_avg_logprob=-5.0,
                     max_no_speech_prob=1.0, max_compression_ratio=0.0,
                     n_segments=0)
    feats["duration_s"] = duration_s
    feats["hyp_words"] = hyp_words
    feats["words_per_sec"] = hyp_words / duration_s if duration_s > 0 else 0.0
    return feats


# ---------- detector ----------
def load_detector(lang):
    path = os.path.join("models", f"detector_{lang}.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run: python src/train_final.py")
    return joblib.load(path)


def predict_risk(det, df):
    return det["model"].predict(df[det["features"]].values)


# ---------- glossary suggestions (same method as term_suggest.py) ----------
def load_glossary(lang):
    path = os.path.join("data", f"legal_glossary_{lang}.txt")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        entries = {normalize(line) for line in f if line.strip()}
    return sorted(e for e in entries if len(e) >= MIN_ENTRY_LEN)


def best_window(entry, text):
    n = len(entry)
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch == " "]
    best_ratio, best_text = 0.0, ""
    for s in starts:
        for length in range(max(1, n - 2), n + 3):
            window = text[s:s + length]
            if not window:
                continue
            r = SequenceMatcher(None, entry, window).ratio()
            if r > best_ratio:
                best_ratio, best_text = r, window
    return best_ratio, best_text


def suggest_terms(text, glossary, threshold, max_items=5):
    """Glossary terms that look like a garbled span of the transcript.
    The transcript itself is never changed."""
    text_n = normalize(text)
    text_c = compact(text_n)
    out = []
    for entry in glossary:
        if compact(entry) in text_c:
            continue  # term already present, nothing to suggest
        ratio, window = best_window(entry, text_n)
        if ratio >= threshold:
            out.append((entry, window.strip(), ratio))
    out.sort(key=lambda t: -t[2])
    return out[:max_items]


def format_suggestions(sugs):
    return "; ".join(f"{w} -> {e} ({r:.2f})" for e, w, r in sugs)