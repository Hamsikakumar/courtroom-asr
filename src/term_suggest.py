import argparse
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--lang", required=True, choices=["ta", "hi", "en"])
args = parser.parse_args()

THRESHOLDS = (0.70, 0.80, 0.90)   # all three are reported, none is picked afterwards
INSPECT_AT = 0.80
MIN_ENTRY_LEN = 4


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] not in ("P", "S"))
    return " ".join(text.split())


def compact(text):
    """Remove spaces so hyphen/space variants (cross-examination vs cross examination) match."""
    return text.replace(" ", "")


def best_window(entry, text):
    """Best fuzzy match of the entry against windows of the text that start at word starts."""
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


def safe_div(a, b):
    return a / b if b else float("nan")


with open(f"data/legal_glossary_{args.lang}.txt", encoding="utf-8") as f:
    glossary = sorted({normalize(line) for line in f if line.strip()})
glossary = [g for g in glossary if len(g) >= MIN_ENTRY_LEN]

df = pd.read_csv(f"data/courtroom_{args.lang}_baseline.csv")
df["reference"] = df["reference"].fillna("").map(normalize)
df["hypothesis"] = df["hypothesis"].fillna("").map(normalize)

records = []
n_terms = n_err = 0
coverage = {g: 0 for g in glossary}

for _, r in df.iterrows():
    ref_c, hyp_c = compact(r["reference"]), compact(r["hypothesis"])
    for entry in glossary:
        e_c = compact(entry)
        in_ref = e_c in ref_c
        in_hyp = e_c in hyp_c
        if in_ref:
            n_terms += 1
            coverage[entry] += 1
            if not in_hyp:
                n_err += 1
        if in_hyp:
            continue  # the term is already in the transcript: nothing to suggest
        ratio, window = best_window(entry, r["hypothesis"])
        records.append(dict(id=r["id"], entry=entry, in_ref=in_ref,
                            ratio=ratio, window=window))

rec = pd.DataFrame(records)
unused = sum(1 for c in coverage.values() if c == 0)

print(f"===== GLOSSARY SUGGESTION ({args.lang}) =====")
print(f"glossary entries: {len(glossary)} ({unused} never occur in any reference) | "
      f"utterances: {len(df)}")
print(f"glossary terms occurring in references: {n_terms}")
print(f"terms missing from the transcript (transcribed wrongly): {n_err}")
print(f"exact term accuracy: {safe_div(n_terms - n_err, n_terms):.3f}")

print("\n----- suggestions by similarity threshold -----")
for t in THRESHOLDS:
    sug = rec[rec["ratio"] >= t]
    hits = sug[sug["in_ref"]]
    print(f"threshold {t:.2f}: {len(sug):>3} suggestions "
          f"({len(sug) / len(df):.1f} per utterance) | correct {len(hits):>2} of {n_err} "
          f"| recall {safe_div(len(hits), n_err):.2f} | precision {safe_div(len(hits), len(sug)):.2f}")

print(f"\n----- term errors and whether they were suggested (threshold {INSPECT_AT}) -----")
for _, r in rec[rec["in_ref"]].iterrows():
    status = "HIT " if r["ratio"] >= INSPECT_AT else "MISS"
    print(f"{status} {r['id']}  term: {r['entry']}  | closest text: {r['window']}  ({r['ratio']:.2f})")

print(f"\n----- false alarms (threshold {INSPECT_AT}) -----")
fa = rec[(~rec["in_ref"]) & (rec["ratio"] >= INSPECT_AT)]
for _, r in fa.iterrows():
    print(f"{r['id']}  suggested: {r['entry']}  | matched text: {r['window']}  ({r['ratio']:.2f})")
if fa.empty:
    print("none")