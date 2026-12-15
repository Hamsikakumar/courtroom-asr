import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
N_REPEATS = 5
FEATURES = [
    "mean_avg_logprob", "min_avg_logprob", "max_no_speech_prob",
    "max_compression_ratio", "n_segments", "duration_s",
    "hyp_words", "words_per_sec",
]

# name -> (model factory, use log1p(WER) as the target?)
MODELS = {
    "RF (raw WER)": (lambda s: RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, random_state=s, n_jobs=-1), False),
    "RF (log1p WER)": (lambda s: RandomForestRegressor(
        n_estimators=300, min_samples_leaf=3, random_state=s, n_jobs=-1), True),
    "Ridge (log1p WER)": (lambda s: make_pipeline(StandardScaler(), Ridge(alpha=1.0)), True),
    "GBM (log1p WER)": (lambda s: GradientBoostingRegressor(
        n_estimators=150, max_depth=2, learning_rate=0.05, random_state=s), True),
}

for lang in ("ta", "hi", "en"):
    df = pd.read_csv(f"data/fleurs_{lang}_baseline.csv")
    df["reference"] = df["reference"].fillna("")
    df["hypothesis"] = df["hypothesis"].fillna("")
    df["ref_words"] = df["reference"].str.split().str.len()
    df["hyp_words"] = df["hypothesis"].str.split().str.len()
    df["words_per_sec"] = df["hyp_words"] / df["duration_s"]
    df["errors"] = df["wer"] * df["ref_words"]

    X = df[FEATURES].values
    y = df["wer"].values
    n = len(df)
    err, words = df["errors"].values, df["ref_words"].values
    is_bad = (y > np.median(y)).astype(int)

    def remaining(score, frac):
        order = np.argsort(-score)
        k = int(round(frac * n))
        return (err.sum() - err[order[:k]].sum()) / words.sum()

    print(f"\n===== {lang}  (corpus WER {err.sum() / words.sum():.3f}) =====")
    base = -df["mean_avg_logprob"].values
    print(f"{'raw avg_logprob ranking':<24} AUROC {roc_auc_score(is_bad, base):.3f} | "
          f"20%: {remaining(base, 0.2):.3f} | 30%: {remaining(base, 0.3):.3f}")

    for name, (make_model, use_log) in MODELS.items():
        target = np.log1p(y) if use_log else y
        preds = []
        for s in range(N_REPEATS):
            kf = KFold(n_splits=5, shuffle=True, random_state=SEED + s)
            preds.append(cross_val_predict(make_model(SEED + s), X, target, cv=kf))
        p = np.mean(preds, axis=0)
        print(f"{name:<24} AUROC {roc_auc_score(is_bad, p):.3f} | "
              f"20%: {remaining(p, 0.2):.3f} | 30%: {remaining(p, 0.3):.3f}")