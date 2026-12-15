import argparse
import time
import unicodedata

import jiwer
import numpy as np
import pandas as pd
from datasets import load_dataset
from faster_whisper import WhisperModel

# short code -> (FLEURS config, Whisper language code)
LANGS = {
    "ta": ("ta_in", "ta"),
    "hi": ("hi_in", "hi"),
    "en": ("en_us", "en"),
}
MODEL_SIZE = "small"
TEMPERATURE = 0.0          # single value = no temperature fallback -> deterministic
CHECKPOINT_EVERY = 25


def normalize(text: str) -> str:
    """Lowercase, drop punctuation/symbols, collapse spaces.
    Uses unicode categories so Indic vowel signs are NOT removed."""
    text = text.lower()
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] not in ("P", "S"))
    return " ".join(text.split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ta", choices=list(LANGS))
    parser.add_argument("--n", type=int, default=300)
    args = parser.parse_args()

    lang_fleurs, lang_whisper = LANGS[args.lang]
    out_csv = f"data/fleurs_{args.lang}_baseline.csv"

    print(f"Language: {args.lang} | utterances: {args.n}")
    print("Loading model...")
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

    print("Streaming FLEURS...")
    ds = load_dataset(
        "google/fleurs", lang_fleurs, split="test",
        streaming=True, trust_remote_code=True,
    )

    rows = []
    for i, ex in enumerate(ds):
        if i >= args.n:
            break

        audio = np.asarray(ex["audio"]["array"], dtype=np.float32)
        sr = ex["audio"]["sampling_rate"]  # FLEURS is 16 kHz
        assert sr == 16000, f"unexpected sampling rate {sr}"

        t0 = time.time()
        segments, info = model.transcribe(
            audio,
            language=lang_whisper,
            beam_size=5,
            temperature=TEMPERATURE,
            vad_filter=False,
        )
        segments = list(segments)  # the generator does the real work here
        elapsed = time.time() - t0

        hyp = " ".join(s.text.strip() for s in segments)
        ref = ex["raw_transcription"]

        ref_n, hyp_n = normalize(ref), normalize(hyp)
        if not ref_n:
            continue

        if segments:
            avg_lp = [s.avg_logprob for s in segments]
            nsp = [s.no_speech_prob for s in segments]
            cr = [s.compression_ratio for s in segments]
            feats = dict(
                mean_avg_logprob=float(np.mean(avg_lp)),
                min_avg_logprob=float(np.min(avg_lp)),
                max_no_speech_prob=float(np.max(nsp)),
                max_compression_ratio=float(np.max(cr)),
                n_segments=len(segments),
            )
        else:  # empty output counts as a total miss
            feats = dict(mean_avg_logprob=-5.0, min_avg_logprob=-5.0,
                         max_no_speech_prob=1.0, max_compression_ratio=0.0,
                         n_segments=0)

        rows.append(dict(
            id=ex["id"],
            duration_s=len(audio) / sr,
            decode_time_s=elapsed,
            reference=ref_n,
            hypothesis=hyp_n,
            wer=jiwer.wer(ref_n, hyp_n),
            cer=jiwer.cer(ref_n, hyp_n),
            **feats,
        ))
        print(f"[{i+1}/{args.n}] WER={rows[-1]['wer']:.2f}  ({elapsed:.1f}s)")

        if len(rows) % CHECKPOINT_EVERY == 0:
            pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n===== SUMMARY =====")
    print(f"language: {args.lang}")
    print(f"utterances: {len(df)}")
    print(f"mean WER (per-utterance): {df['wer'].mean():.3f}")
    print(f"corpus WER: {jiwer.wer(df['reference'].tolist(), df['hypothesis'].tolist()):.3f}")
    print(f"corpus CER: {jiwer.cer(df['reference'].tolist(), df['hypothesis'].tolist()):.3f}")
    print(f"median decode time: {df['decode_time_s'].median():.1f}s")
    print(f"saved to {out_csv}")


if __name__ == "__main__":
    main()