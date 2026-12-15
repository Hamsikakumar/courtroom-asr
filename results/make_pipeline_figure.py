import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# (label, evaluated in this paper?)
STAGES = [
    ("1. Audio preprocessing\n+ VAD", False),
    ("2. Speaker\ndiarization", False),
    ("3. Language\nidentification", False),
    ("4. Multilingual ASR\n(Whisper)", True),
    ("5. Legal language\nprocessing", False),
    ("6. Retrieval-based\nverification\n(glossary lookup)", True),
    ("7. Confidence and\nrisk scoring", True),
    ("8. Selective human\nverification\n(simulated)", True),
]

W, H = 2.3, 1.3
XS = [0.3, 2.95, 5.6, 8.25]
YS = [3.2, 0.7]

fig, ax = plt.subplots(figsize=(11, 4.8))
ax.set_xlim(0, 10.9)
ax.set_ylim(0, 4.8)
ax.axis("off")

for i, (label, done) in enumerate(STAGES):
    x, y = XS[i % 4], YS[i // 4]
    ax.add_patch(FancyBboxPatch(
        (x, y), W, H, boxstyle="round,pad=0.03,rounding_size=0.12",
        linewidth=1.8, edgecolor="black",
        facecolor="#dbe9f6" if done else "white",
        linestyle="-" if done else "--"))
    ax.text(x + W / 2, y + H / 2, label, ha="center", va="center", fontsize=9)


def arrow(p1, p2):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=1.5))


for row in range(2):
    y = YS[row] + H / 2
    for c in range(3):
        arrow((XS[c] + W, y), (XS[c + 1], y))

# connector from stage 4 (end of row 1) back to stage 5 (start of row 2)
mid = (YS[0] + YS[1] + H) / 2
x4 = XS[3] + W / 2
x5 = XS[0] + W / 2
ax.plot([x4, x4], [YS[0], mid], color="black", lw=1.5)
ax.plot([x4, x5], [mid, mid], color="black", lw=1.5)
arrow((x5, mid), (x5, YS[1] + H))

ax.text(5.45, 0.2,
        "Shaded, solid border: evaluated in this paper     "
        "Dashed border: framework design only",
        ha="center", fontsize=9)
plt.savefig("results/fig_pipeline.png", dpi=300, bbox_inches="tight")
print("saved results/fig_pipeline.png")