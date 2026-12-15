import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FEATURES = [
    "mean_avg_logprob", "min_avg_logprob", "max_no_speech_prob",
    "max_compression_ratio", "n_segments", "duration_s",
    "hyp_words", "words_per_sec",
]

os.makedirs("models", exist_ok=True)
for lang in ("ta", "hi", "en"):
    df = pd.read_csv(f"data/fleurs_{lang}_baseline.csv")
    df["hypothesis"] = df["hypothesis"].fillna("")
    df["hyp_words"] = df["hypothesis"].str.split().str.len()
    df["words_per_sec"] = df["hyp_words"] / df["duration_s"]

    model = RandomForestRegressor(
        n_estimators=500, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    model.fit(df[FEATURES].values, df["wer"].values)
    joblib.dump({"model": model, "features": FEATURES}, f"models/detector_{lang}.joblib")
    print(f"{lang}: trained on {len(df)} FLEURS utterances -> models/detector_{lang}.joblib")