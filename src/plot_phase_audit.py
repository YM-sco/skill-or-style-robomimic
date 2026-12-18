"""Plot paired Can coefficients and empirical weight distributions from CSV files."""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import numpy as np
from base import ROOT, OUT, read

INK, BLUE, GREEN, ORANGE, LINE = "#162e42", "#516b82", "#007466", "#b34729", "#d7e1e6"


def draw(folder, destination):
    fits = [r for r in read("phase_by_pair", folder) if r["sample"] != "all"]
    rows = read("phase_weights", folder)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": BLUE, "ytick.color": BLUE, "axes.edgecolor": LINE,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.3, 3.0))
    fig.subplots_adjust(left=.088, right=.972, top=.78, bottom=.20, wspace=.35)
    for ax, title in [(a, "A   Tier contrast by operator pair"), (b, "B   Huber weights in the pooled fit")]:
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold", pad=28)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
    a.axvline(0, lw=1, ls="--", color=BLUE)
    for y, r in enumerate(fits):
        x = float(r["ols"]), float(r["huber"])
        a.plot(x, [y, y], color=LINE, lw=3)
        for i, (method, color, marker) in enumerate([("OLS", BLUE, "o"), ("Huber", GREEN, "D")]):
            a.scatter(x[i], y, c=color, marker=marker, s=35, label=method if y == 0 else None, zorder=3)
            a.annotate(f"{x[i]:.3f}".replace("-", "−"), (x[i], y),
                       xytext=(0, 8 if i else -13), textcoords="offset points",
                       ha="center", fontsize=8, color=color)
    a.set(yticks=range(4), yticklabels=[r["sample"] for r in fits], ylim=(3.55, -.55),
          xlim=(-.1, .61), xlabel="Adjusted log ratio, better minus worse")
    b.grid(axis="y", color=LINE, linewidth=.7)
    for multi, color, label in [(False, BLUE, "Single"), (True, ORANGE, "Multiple")]:
        w = sorted(float(r["weight"]) for r in rows if (int(r["switches"]) > 2) == multi)
        b.step([0, *w, 1], np.r_[0, np.arange(1, len(w)+1)/len(w), 1], where="post", lw=2.1,
               color=color, label=f"{label} (n={len(w)})")
    b.set(xlim=(0, 1.025), ylim=(-.025, 1.05), xlabel="Final IRLS weight",
          yticks=np.arange(5)/4, yticklabels=["0%", "25%", "50%", "75%", "100%"])
    for ax in (a, b):
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2,
                  fontsize=9, borderaxespad=0, handlelength=1.3, columnspacing=1.3)
    destination.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(destination / ("06_phase_audit." + ext), dpi=180, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--reference", action="store_true")
    args = cli.parse_args()
    draw(ROOT / "reference/train" if args.reference else OUT, ROOT / "figures")
