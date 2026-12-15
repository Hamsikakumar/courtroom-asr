import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

parser = argparse.ArgumentParser()
parser.add_argument("--lang", required=True, choices=["ta", "hi", "en"])
parser.add_argument("--features", default="all", choices=["all", "decoder"])
args = parser.parse_args()

ALL = [
    "mean_avg_logprob", "min_avg_logprob", "max_no_speech_prob",
    "max_compression_ratio", "n_segments", "duration_s",
    "hyp_words", "words_per_sec",
]
# decoder-only: no features that depend on recording length or silence padding
DECODER = [
    "mean_avg_logprob", "min_avg_logprob", "max_no_speech_prob",
    "max_compression_ratio", "n_segments",
]
FEATURES = ALL if args.features == "all" else DECODER


def load(path):
    df = pd.read_csv(path)
    df["reference"] = df["reference"].fillna("")
    df["hypothesis"] = df["hypothesis"].fillna("")
    df["ref_words"] = df["reference"].str.split().str.len()
    df["hyp_words"] = df["hypothesis"].str.split().str.len()
    df["words_per_sec"] = df["hyp_words"] / df["duration_s"]
    df["errors"] = df["wer"] * df["ref_words"]
    return df


train = load(f"data/fleurs_{args.lang}_baseline.csv")
test = load(f"data/courtroom_{args.lang}_baseline.csv")

# detector trained on FLEURS only, averaged over 5 seeds for stability
preds = []
for s in range(5):
    model = RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, random_state=42 + s, n_jobs=-1
    )
    model.fit(train[FEATURES].values, train["wer"].values)
    preds.append(model.predict(test[FEATURES].values))
pred = np.mean(preds, axis=0)
test = test.assign(pred_wer=pred)

n = len(test)
y = test["wer"].values
err = test["errors"].values
words = test["ref_words"].values
total_wer = err.sum() / words.sum()

print(f"===== DOMAIN SHIFT ({args.lang}, features: {args.features}) "
      f"train FLEURS ({len(train)}) -> test courtroom ({n}) =====")
print(f"FLEURS corpus WER:    {train['errors'].sum() / train['ref_words'].sum():.3f}")
print(f"Courtroom corpus WER: {total_wer:.3f}")
print(f"mean predicted WER on courtroom set: {pred.mean():.3f} (actual mean {y.mean():.3f})")

print("\n----- FEATURE SHIFT (courtroom mean vs FLEURS mean; shift in FLEURS std units) -----")
for f in ALL:
    mu, sd = train[f].mean(), train[f].std()
    z = (test[f].mean() - mu) / sd if sd > 0 else 0.0
    print(f"{f:<24} FLEURS {mu:>8.2f} | courtroom {test[f].mean():>8.2f} | shift {z:+.2f}")

print("\n----- PER-UTTERANCE -----")
print(f"{'id':<7}{'WER':>6}{'pred':>7}{'logprob':>9}{'compr':>7}{'dur':>6}{'hyp/ref words':>15}")
for _, r in test.iterrows():
    words_txt = f"{int(r['hyp_words'])}/{int(r['ref_words'])}"
    print(f"{r['id']:<7}{r['wer']:>6.2f}{r['pred_wer']:>7.2f}{r['mean_avg_logprob']:>9.2f}"
          f"{r['max_compression_ratio']:>7.2f}{r['duration_s']:>6.1f}{words_txt:>15}")

print("\n----- DETECTION -----")
rho, _ = spearmanr(pred, y)
print(f"Spearman (predicted vs true WER): {rho:.3f}")
is_bad = (y > np.median(y)).astype(int)
base = -test["mean_avg_logprob"].values
if is_bad.min() != is_bad.max():
    print(f"AUROC, detector:          {roc_auc_score(is_bad, pred):.3f}")
    print(f"AUROC, avg_logprob alone: {roc_auc_score(is_bad, base):.3f}")
    rng = np.random.default_rng(42)
    aucs_d, aucs_l = [], []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        b = is_bad[idx]
        if b.min() == b.max():
            continue
        aucs_d.append(roc_auc_score(b, pred[idx]))
        aucs_l.append(roc_auc_score(b, base[idx]))
    lo_d, hi_d = np.percentile(aucs_d, [2.5, 97.5])
    lo_l, hi_l = np.percentile(aucs_l, [2.5, 97.5])
    print(f"bootstrap 95% CI, detector:  [{lo_d:.3f}, {hi_d:.3f}]")
    print(f"bootstrap 95% CI, logprob:   [{lo_l:.3f}, {hi_l:.3f}]")
else:
    print("AUROC: not defined (too many utterances with identical WER)")


def remaining(order, k):
    return (err.sum() - err[order[:k]].sum()) / words.sum()


orders = {
    "detector": np.argsort(-pred),
    "logprob": np.argsort(test["mean_avg_logprob"].values),
    "sequential": np.arange(n),
    "oracle": np.argsort(-err),
}

print("\n===== REMAINING WER AFTER REVIEWING TOP X% (point estimates, small n) =====")
for f in (0.1, 0.2, 0.3, 0.5):
    k = int(round(f * n))
    rand = (1 - k / n) * total_wer
    line = " | ".join(f"{name} {remaining(o, k):.3f}" for name, o in orders.items())
    print(f"{int(f*100):>3}% ({k:>2} utts) -> random {rand:.3f} | {line}")