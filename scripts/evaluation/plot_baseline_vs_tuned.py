"""Chart: baseline vs tuned test accuracy for the 8 models (4 algorithms x English / Malay).

    python scripts/evaluation/plot_baseline_vs_tuned.py

Baseline = default settings, 5k TF-IDF (notebooks 01 / 04). Tuned = GridSearchCV, 5-fold (method B, the chosen
tuning method in notebooks 03 / 06). Writes reports/figures/baseline_vs_tuned.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import FIGURES  # noqa: E402

BASELINE, TUNED = "#f47230", "#257de0"          # categorical slots 2 and 1 (validated pair)
INK, MUTED, GRID = "#1a202c", "#5a6472", "#e6e9ee"
MODELS = ["Logistic Regression", "Gradient Boosting", "Random Forest", "Naive Bayes"]


def main():
    rows = []
    for lang, name in [("welfake", "English"), ("malay", "Malay")]:
        t = pd.read_csv(ROOT / "reports" / f"{lang}_tuning_methods.csv")
        t = t[t.method.str.startswith("B")].set_index("model")
        for m in MODELS:
            rows.append({"lang": name, "model": m, "baseline": 100 * t.at[m, "baseline_accuracy"],
                         "tuned": 100 * t.at[m, "accuracy"]})
    d = pd.DataFrame(rows)

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), sharex=True)
    for ax, lang in zip(axes, ["English", "Malay"]):
        g = d[d.lang == lang].reset_index(drop=True)
        y = range(len(g))[::-1]
        for yi, r in zip(y, g.itertuples()):
            ax.plot([r.baseline, r.tuned], [yi, yi], color="#c3c9d2", lw=2, zorder=1, solid_capstyle="round")
            ax.scatter(r.baseline, yi, s=70, color=BASELINE, edgecolor="white", linewidth=2, zorder=3)
            ax.scatter(r.tuned, yi, s=70, color=TUNED, edgecolor="white", linewidth=2, zorder=3)
            ax.text(r.baseline - 0.35, yi, f"{r.baseline:.2f}", ha="right", va="center", fontsize=8, color=MUTED)
            ax.text(r.tuned + 0.35, yi, f"{r.tuned:.2f}", ha="left", va="center", fontsize=8.5, color=INK, fontweight="bold")
            ax.text(101.6, yi, f"+{r.tuned - r.baseline:.2f} pp", ha="right", va="center", fontsize=8.5, color=INK)
        ax.set_yticks(list(y)); ax.set_yticklabels(g.model, color=INK)
        ax.set_title(f"{lang} ({'WELFake' if lang == 'English' else 'Malay corpus'})", loc="left", fontsize=10.5,
                     color=INK, fontweight="bold")
        ax.set_xlim(82, 102); ax.set_ylim(-0.6, len(g) - 0.4)
        ax.set_xticks(range(84, 101, 4)); ax.set_xticklabels([f"{v}%" for v in range(84, 101, 4)], color=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c9d2"); ax.tick_params(length=0)
        ax.text(101.6, len(g) - 0.45, "gain", ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[0].set_xlabel("Test accuracy", color=MUTED); axes[1].set_xlabel("Test accuracy", color=MUTED)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, markeredgecolor="white") for c in (BASELINE, TUNED)]
    fig.legend(handles, ["Baseline (default settings, 5k TF-IDF)", "Tuned (GridSearchCV, 5-fold)"], loc="upper center",
               ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.62, 1.01))
    fig.suptitle("Baseline vs tuned accuracy, 8 models", x=0.01, y=1.0, ha="left", fontsize=12, color=INK, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIGURES / "baseline_vs_tuned.png"
    plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    print("saved", out)
    print(d.assign(gain=d.tuned - d.baseline).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
