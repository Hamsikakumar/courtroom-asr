import argparse
import os
import time
import unicodedata

import jiwer
import librosa
import numpy as np
import pandas as pd
from faster_whisper import WhisperModel

MODEL_SIZE = "small"
TEMPERATURE = 0.0
EXTS = ("wav", "mp3", "flac", "ogg", "m4a")


def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] not in ("P", "S"))
    return " ".join(text.split())


def find_audio(folder: str, idx: int):
    for ext in EXTS:
        path = os.path.join(folder, f"{idx:02d}.{ext}")
        if os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["ta", "hi", "en"])
    args = parser.parse_args()

    sent_path = f"data/courtroom/{args.lang}_sentences.txt"
    audio_dir = f"data/courtroom/{args.lang}"
    out_csv = f"data/courtroom_{args.lang}_baseline.csv"

    with open(sent_path, encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]
    print(f"{len(sentences)} reference sentences loaded from {sent_path}")

    print("Loading model...")
    model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")

    rows = []
    for idx, ref in enumerate(sentences, start=1):
        path = find_audio(audio_dir, idx)
        if path is None:
            print(f"[{idx:02d}] no audio file found, skipping")
            continue

        audio, _ = librosa.load(path, sr=16000, mono=True)
        audio = audio.astype(np.float32)

        t0 = time.time()
        segments, info = model.transcribe(
            audio, language=args.lang, beam_size=5,
            temperature=TEMPERATURE, vad_filter=False,
        )
        segments = list(segments)
        elapsed = time.time() - t0

        hyp = " ".join(s.text.strip() for s in segments)
        ref_n, hyp_n = normalize(ref), normalize(hyp)

        if segments:
            feats = dict(
                mean_avg_logprob=float(np.mean([s.avg_logprob for s in segments])),
                min_avg_logprob=float(np.min([s.avg_logprob for s in segments])),
                max_no_speech_prob=float(np.max([s.no_speech_prob for s in segments])),
                max_compression_ratio=float(np.max([s.compression_ratio for s in segments])),
                n_segments=len(segments),
            )
        else:
            feats = dict(mean_avg_logprob=-5.0, min_avg_logprob=-5.0,
                         max_no_speech_prob=1.0, max_compression_ratio=0.0,
                         n_segments=0)

        rows.append(dict(
            id=f"{args.lang}_{idx:02d}",
            duration_s=len(audio) / 16000,
            decode_time_s=elapsed,
            reference=ref_n,
            hypothesis=hyp_n,
            wer=jiwer.wer(ref_n, hyp_n),
            cer=jiwer.cer(ref_n, hyp_n),
            **feats,
        ))
        print(f"[{idx:02d}] WER={rows[-1]['wer']:.2f} ({elapsed:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n===== SUMMARY =====")
    print(f"language: {args.lang}")
    print(f"utterances: {len(df)}")
    print(f"mean WER (per-utterance): {df['wer'].mean():.3f}")
    print(f"corpus WER: {jiwer.wer(df['reference'].tolist(), df['hypothesis'].tolist()):.3f}")
    print(f"corpus CER: {jiwer.cer(df['reference'].tolist(), df['hypothesis'].tolist()):.3f}")
    print(f"saved to {out_csv}")


if __name__ == "__main__":
    main()