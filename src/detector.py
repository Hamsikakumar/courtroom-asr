import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict

parser = argparse.ArgumentParser()
parser.add_argument("--lang", default="ta", choices=["ta", "hi", "en"])
args = parser.parse_args()

IN_CSV = f"data/fleurs_{args.lang}_baseline.csv"
OUT_PNG = f"results/selective_review_{args.lang}.png"
OUT_CSV = f"results/selective_review_curve_{args.lang}.csv"
SEED = 42
N_REPEATS = 5
N_BOOT = 1000

df = pd.read_csv(IN_CSV)
df["reference"] = df["reference"].fillna("")
df["hypothesis"] = df["hypothesis"].fillna("")

df["ref_words"] = df["reference"].str.split().str.len()
df["hyp_words"] = df["hypothesis"].str.split().str.len()
df["words_per_sec"] = df["hyp_words"] / df["duration_s"]
df["errors"] = df["wer"] * df["ref_words"]

# Only features available at inference time (no reference text!)
FEATURES = [
    "mean_avg_logprob", "min_avg_logprob", "max_no_speech_prob",
    "max_compression_ratio", "n_segments", "duration_s",
    "hyp_words", "words_per_sec",
]
y = df["wer"].values
n = len(df)
err = df["errors"].values
words = df["ref_words"].values
lp = df["mean_avg_logprob"].values
is_bad = (y > np.median(y)).astype(int)


def cv_predict(cols):
    """Out-of-fold WER predictions, averaged over repeated 5-fold CV."""
    X = df[cols].values
    preds = []
    for s in range(N_REPEATS):
        model = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=3, random_state=SEED + s, n_jobs=-1
        )
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED + s)
        preds.append(cross_val_predict(model, X, y, cv=kf))
    return np.mean(preds, axis=0)


# ---- 1) detector ----
pred_wer = cv_predict(FEATURES)
rho, _ = spearmanr(pred_wer, y)
auroc = roc_auc_score(is_bad, pred_wer)
auroc_base = roc_auc_score(is_bad, -lp)

print(f"===== DETECTOR ({args.lang}) =====")
print(f"utterances: {n}")
print(f"corpus WER: {err.sum() / words.sum():.3f}")
print(f"median decode time: {df['decode_time_s'].median():.1f}s "
      f"(median audio length {df['duration_s'].median():.1f}s)")
print(f"Spearman (predicted vs true WER): {rho:.3f}")
print(f"AUROC, detector:            {auroc:.3f}")
print(f"AUROC, avg_logprob alone:   {auroc_base:.3f}")

# ---- 2) selective review simulation ----
fracs = np.linspace(0, 1, 21)


def curve(order, e, w):
    cum = np.concatenate([[0], np.cumsum(e[order])])
    ks = np.round(fracs * len(e)).astype(int)
    return (e.sum() - cum[ks]) / w.sum()


def random_curve(e, w):
    return (1 - fracs) * e.sum() / w.sum()


detector_curve = curve(np.argsort(-pred_wer), err, words)
logprob_curve = curve(np.argsort(lp), err, words)
oracle_curve = curve(np.argsort(-err), err, words)
rand_curve = random_curve(err, words)

res = pd.DataFrame({
    "review_fraction": fracs,
    "random": rand_curve,
    "logprob_only": logprob_curve,
    "detector": detector_curve,
    "oracle": oracle_curve,
})
res.to_csv(OUT_CSV, index=False)

CHECK = (0.1, 0.2, 0.3, 0.5)
print("\n===== REMAINING WER AFTER REVIEWING TOP X% =====")
for f in CHECK:
    r = res.iloc[int(round(f * 20))]
    closed = (r["random"] - r["detector"]) / (r["random"] - r["oracle"])
    print(f"{int(f*100):>3}% -> random {r['random']:.3f} | logprob {r['logprob_only']:.3f} | "
          f"detector {r['detector']:.3f} | oracle {r['oracle']:.3f} | "
          f"gap to oracle closed: {closed*100:.0f}%")

# ---- 3) bootstrap confidence intervals ----
rng = np.random.default_rng(SEED)
d_rand, d_lp, d_auc = [], [], []
for _ in range(N_BOOT):
    idx = rng.integers(0, n, n)
    e, w = err[idx], words[idx]
    det = curve(np.argsort(-pred_wer[idx]), e, w)
    base = curve(np.argsort(lp[idx]), e, w)
    rnd = random_curve(e, w)
    d_rand.append(rnd - det)
    d_lp.append(base - det)
    b = is_bad[idx]
    if b.min() != b.max():
        d_auc.append(roc_auc_score(b, pred_wer[idx]) - roc_auc_score(b, -lp[idx]))
d_rand, d_lp = np.array(d_rand), np.array(d_lp)


def ci(a):
    return np.percentile(a, [2.5, 97.5])


print("\n===== BOOTSTRAP 95% CI (positive = detector better) =====")
for f in CHECK:
    j = int(round(f * 20))
    lo1, hi1 = ci(d_rand[:, j])
    lo2, hi2 = ci(d_lp[:, j])
    print(f"{int(f*100):>3}% | vs random: {d_rand[:, j].mean():+.3f} [{lo1:+.3f}, {hi1:+.3f}] | "
          f"vs logprob: {d_lp[:, j].mean():+.3f} [{lo2:+.3f}, {hi2:+.3f}]")
lo, hi = ci(np.array(d_auc))
print(f"AUROC gain over logprob: {np.mean(d_auc):+.3f} [{lo:+.3f}, {hi:+.3f}]")

# ---- 4) feature importance + ablation ----
full_model = RandomForestRegressor(
    n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1
).fit(df[FEATURES].values, y)
imp = sorted(zip(FEATURES, full_model.feature_importances_), key=lambda t: -t[1])
print("\n===== FEATURE IMPORTANCE (random forest) =====")
for name, v in imp:
    print(f"{name:<24}{v:.3f}")

FEATURE_SETS = {
    "logprob features only": ["mean_avg_logprob", "min_avg_logprob"],
    "logprob + no-speech": ["mean_avg_logprob", "min_avg_logprob", "max_no_speech_prob"],
    "length/repetition only": ["max_compression_ratio", "n_segments", "duration_s",
                               "hyp_words", "words_per_sec"],
    "all features": FEATURES,
}
print("\n===== ABLATION (AUROC | remaining WER at 20% and 30% review) =====")
for name, cols in FEATURE_SETS.items():
    p = cv_predict(cols)
    c = curve(np.argsort(-p), err, words)
    print(f"{name:<26} AUROC {roc_auc_score(is_bad, p):.3f} | "
          f"20%: {c[4]:.3f} | 30%: {c[6]:.3f}")

# ---- 5) plot ----
plt.figure(figsize=(7, 4.5))
plt.plot(fracs * 100, rand_curve, "--", label="Random")
plt.plot(fracs * 100, logprob_curve, label="avg_logprob only")
plt.plot(fracs * 100, detector_curve, linewidth=2, label="Detector (ours)")
plt.plot(fracs * 100, oracle_curve, ":", label="Oracle")
plt.xlabel("Utterances sent for human review (%)")
plt.ylabel("Remaining corpus WER")
plt.title(f"Selective review, FLEURS {args.lang}")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200)
print(f"\nsaved {OUT_PNG} and {OUT_CSV}")