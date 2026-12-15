import argparse

import jiwer
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--lang", required=True, choices=["ta", "hi", "en"])
args = parser.parse_args()

df = pd.read_csv(f"data/courtroom_{args.lang}_baseline.csv")
df["reference"] = df["reference"].fillna("")
df["hypothesis"] = df["hypothesis"].fillna("")
refs = df["reference"].tolist()

TAMIL_LO, TAMIL_HI = "\u0b80", "\u0bff"


def tamil_share(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(TAMIL_LO <= c <= TAMIL_HI for c in letters) / len(letters)


print(f"{'id':<7}{'dur':>6}{'WER':>7}{'best_match':>12}{'best_WER':>10}"
      f"{'empty':>7}{'tamil%':>8}{'logprob':>9}{'no_speech':>11}")
for i, r in df.iterrows():
    hyp = r["hypothesis"]
    scores = [jiwer.wer(ref, hyp) if hyp else 1.0 for ref in refs]
    best = min(range(len(scores)), key=lambda j: scores[j])
    best_id = df.loc[best, "id"]
    empty = "yes" if not hyp else "no"
    share = tamil_share(hyp)
    print(f"{r['id']:<7}{r['duration_s']:>6.1f}{r['wer']:>7.2f}{best_id:>12}"
          f"{scores[best]:>10.2f}{empty:>7}{share:>8.2f}"
          f"{r['mean_avg_logprob']:>9.2f}{r['max_no_speech_prob']:>11.2f}")


def show(rows, title):
    print(f"\n----- {title} -----")
    for _, r in rows.iterrows():
        print(f"{r['id']}  WER={r['wer']:.2f}  CER={r['cer']:.2f}")
        print(f"REF: {r['reference']}")
        print(f"HYP: {r['hypothesis']}\n")


show(df.head(3), "first 3 utterances")
show(df.iloc[3:].sort_values("wer", ascending=False).head(3), "3 worst of the rest")