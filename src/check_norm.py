import argparse
import shutil
import unicodedata

import jiwer
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--lang", required=True, choices=["ta", "hi", "en"])
parser.add_argument("--apply", action="store_true",
                    help="rewrite the CSV with NFC-normalized text and recomputed WER/CER")
args = parser.parse_args()

path = f"data/fleurs_{args.lang}_baseline.csv"
df = pd.read_csv(path)
df["reference"] = df["reference"].fillna("")
df["hypothesis"] = df["hypothesis"].fillna("")


def nfc(t: str) -> str:
    return " ".join(unicodedata.normalize("NFC", t).split())


ref2 = df["reference"].map(nfc)
hyp2 = df["hypothesis"].map(nfc)

print(f"===== NORMALIZATION CHECK ({args.lang}) =====")
print(f"references changed by NFC:  {(ref2 != df['reference']).sum()} / {len(df)}")
print(f"hypotheses changed by NFC:  {(hyp2 != df['hypothesis']).sum()} / {len(df)}")
print(f"hypotheses containing Latin letters: "
      f"{df['hypothesis'].str.contains(r'[a-z]').sum()}")
print(f"references containing Latin letters: "
      f"{df['reference'].str.contains(r'[a-z]').sum()}")
print(f"hypotheses containing digits: {df['hypothesis'].str.contains(r'[0-9]').sum()}")
print(f"references containing digits: {df['reference'].str.contains(r'[0-9]').sum()}")

before = jiwer.wer(df["reference"].tolist(), df["hypothesis"].tolist())
after = jiwer.wer(ref2.tolist(), hyp2.tolist())
print(f"\ncorpus WER before NFC: {before:.3f}")
print(f"corpus WER after NFC:  {after:.3f}")

pd.set_option("display.max_colwidth", 140)
print("\n----- 6 random rows (reference / hypothesis) -----")
for _, r in df.sample(6, random_state=1).iterrows():
    print(f"REF: {r['reference']}\nHYP: {r['hypothesis']}\nWER: {r['wer']:.2f}\n")

if args.apply:
    shutil.copy(path, path + ".bak")
    df["reference"], df["hypothesis"] = ref2, hyp2
    df["wer"] = [jiwer.wer(r, h) for r, h in zip(df["reference"], df["hypothesis"])]
    df["cer"] = [jiwer.cer(r, h) for r, h in zip(df["reference"], df["hypothesis"])]
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"rewrote {path} (backup saved as {path}.bak)")