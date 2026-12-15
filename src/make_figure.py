import pandas as pd
import matplotlib.pyplot as plt

LANGS = [("ta", "Tamil"), ("hi", "Hindi"), ("en", "English")]

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (code, name) in zip(axes, LANGS):
    d = pd.read_csv(f"results/selective_review_curve_{code}.csv")
    x = d["review_fraction"] * 100
    ax.plot(x, d["random"], "--", label="Random")
    ax.plot(x, d["logprob_only"], label="avg_logprob ranking")
    ax.plot(x, d["detector"], linewidth=2, label="Detector (ours)")
    ax.plot(x, d["oracle"], ":", label="Oracle")
    ax.set_title(f"{name} (baseline WER {d['random'].iloc[0] * 100:.1f}%)")
    ax.set_xlabel("Utterances reviewed (%)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Remaining corpus WER")
axes[0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("results/fig_selective_review.png", dpi=300)
print("saved results/fig_selective_review.png")