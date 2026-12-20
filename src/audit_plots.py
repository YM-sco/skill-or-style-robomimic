"""Draw the operator-audit figures from saved tables. No statistics are computed here.

    python src/audit_plots.py                      English figures from reference/audit into assets/
    python src/audit_plots.py --lang zh --out DIR  Chinese PDF figures (needs the Songti SC font)
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--lang", choices=["en", "zh"], default="en")
parser.add_argument("--out", type=Path, default=ROOT / "assets")
parser.add_argument("--format", choices=["png", "pdf"], default=None)
args = parser.parse_args()
FMT = args.format or ("pdf" if args.lang == "zh" else "png")
D, ZH = ROOT / "reference" / "audit", args.lang == "zh"
args.out.mkdir(parents=True, exist_ok=True)
TASKS, PAIRS = ["lift", "can", "square"], ["B1W1", "B2W2", "B1W2", "B2W1"]
INK, MUTED, GRID = "#191919", "#666666", "#E3E3E3"
BLUE, ORANGE = "#257de0", "#f47230"
GREYS = ["#8C8C8C", "#B0B0B0", "#D2D2D2"]
mpl.rcParams.update({"font.family": ["STIXGeneral", "Songti SC"] if ZH else ["STIXGeneral"], "mathtext.fontset": "stix", "pdf.fonttype": 42, "font.size": 9.5,
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#9A9A9A",
                     "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2.5,
                     "ytick.major.size": 0, "axes.unicode_minus": True, "legend.frameon": False})
pair = lambda p: p[:2] + "–" + p[2:]


def save(fig, name):
    fig.savefig(args.out / f"{name}.{FMT}", bbox_inches="tight", pad_inches=.02 if FMT == "pdf" else .08, dpi=220)
    plt.close(fig)


# Figure 1: pairwise AUROC
d = pd.read_csv(D / "pairs.csv").set_index(["task", "score"])
fig, axs = plt.subplots(1, 3, figsize=(6.6, 1.5), sharey=True)
fig.subplots_adjust(wspace=.1)
for ax, t in zip(axs, TASKS):
    for j, p in enumerate(PAIRS):
        T, raw, nrm = (d.loc[(t, k), p] for k in ["T", "V3", "V3_norm"])
        ax.axhline(j, color=GRID, lw=.7, zorder=0)
        ax.annotate("", (nrm, j), (raw, j), arrowprops=dict(arrowstyle="-", color="#9A9A9A", lw=1.3, shrinkA=0, shrinkB=0))
        ax.scatter(T, j - .25, s=20, facecolor="white", edgecolor=MUTED, lw=1, marker="D", zorder=3)
        ax.scatter(raw, j, s=34, color=ORANGE, marker="s", edgecolor="white", lw=.7, zorder=4)
        ax.scatter(nrm, j, s=40, color=BLUE, marker="o", edgecolor="white", lw=.7, zorder=5)
    ax.axvline(.5, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=1)
    ax.set(xlim=(-.04, 1.04), ylim=(3.5, -.6), xticks=[0, .25, .5, .75, 1], xticklabels=["0", ".25", ".5", ".75", "1"])
    ax.set_title(t.title(), fontsize=10.5, pad=3)
    ax.set_yticks(range(4), [pair(p) for p in PAIRS])
axs[1].set_xlabel("AUROC（高档排在低档之前的概率）" if ZH else "AUROC (better tier ranked above worse)")
fig.legend([Line2D([], [], marker="s", color=ORANGE, ls="", ms=5.5), Line2D([], [], marker="o", color=BLUE, ls="", ms=6),
            Line2D([], [], marker="D", mfc="white", mec=MUTED, ls="", ms=4.5)],
           ["原始平滑度", "幅度归一化平滑度", "时长"] if ZH else ["Raw smoothness", "Amplitude-normalised smoothness", "Duration"], ncol=3, loc="lower center",
           bbox_to_anchor=(.5, -.35), handletextpad=.2, columnspacing=1.8)
save(fig, "pairs")

# Figure 2: duration bands change who is compared
b = pd.read_csv(D / "bands.csv").query("score == 'position3'")
fig, axs = plt.subplots(1, 4, figsize=(6.6, 1.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
for i, t in enumerate(["can", "square"]):
    r = b[b.task == t].reset_index(drop=True)
    names = [("全部" if ZH else "All") if v.lo == 0 else f"{v.lo}–{v.hi}" for v in r.itertuples()]
    ax, ay = axs[2 * i], axs[2 * i + 1]
    left = [0] * len(r)
    for p, c in zip(["B2W1", "B1W1", "B2W2", "B1W2"], [BLUE] + GREYS):
        ax.barh(range(4), r["w_" + p], left=left, color=c, height=.56, edgecolor="white", lw=1)
        left = [u + v for u, v in zip(left, r["w_" + p])]
    for j, v in enumerate(r.w_B2W1):
        ax.text(v / 2, j, f"{v:.0%}", color="white", ha="center", va="center", fontsize=8.5)
    ax.set(xlim=(0, 1), ylim=(3.5, -.5), xticks=[0, .5, 1], xticklabels=["0", ".5", "1"])
    ax.set_yticks(range(4), names)
    ax.set_xlabel("配对权重" if ZH else "Pair weight")
    ax.set_title(t.title(), fontsize=10.5, pad=3, loc="left")
    comp = r.auroc.iloc[0] + r.composition
    for j in range(4):
        ay.axhline(j, color=GRID, lw=.7, zorder=0)
    ay.plot(comp, range(4), color=ORANGE, lw=1, ls=(0, (3, 2)), zorder=2)
    ay.scatter(comp, range(4), s=46, marker="s", facecolor="white", edgecolor=ORANGE, lw=1.2, zorder=3)
    ay.scatter(r.auroc, range(4), s=17, color=INK, zorder=4)
    ay.axvline(.5, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=1)
    ay.set(xlim=(.35, 1.02), ylim=(3.5, -.5), xticks=[.5, .75, 1], xticklabels=[".5", ".75", "1"])
    ay.set_yticks([])
    ay.set_xlabel("AUROC")
fig.subplots_adjust(wspace=.16)
for k in (2, 3):
    q = axs[k].get_position(); axs[k].set_position([q.x0 + .065, q.y0, q.width, q.height])
fig.legend([Patch(color=BLUE), *[Patch(color=c) for c in GREYS], Line2D([], [], marker="o", color=INK, ls="", ms=4.5),
            Line2D([], [], marker="s", mfc="white", mec=ORANGE, color=ORANGE, ls=(0, (3, 2)), lw=1, ms=6)],
           ["B2–W1", "B1–W1", "B2–W2", "B1–W2", *(["实际 AUROC", "仅改变人员构成"] if ZH else ["Observed", "Composition only"])], ncol=6, loc="lower center",
           bbox_to_anchor=(.54, -.43), handletextpad=.4, columnspacing=1.2, handlelength=1.3, fontsize=9)
save(fig, "bands")

# Figure 3: predicted and observed transfer
p = pd.read_csv(D / "predicted_transfer.csv")
fig, ax = plt.subplots(figsize=(2.55, 1.85))
ax.plot([0, 1], [0, 1], color="#9A9A9A", lw=.8)
ax.axhline(.5, color=GRID, lw=.8, zorder=0); ax.axvline(.5, color=GRID, lw=.8, zorder=0)
for t, m in zip(TASKS, ["o", "^", "D"]):
    for group, c in [(["B1W1", "B2W2"], BLUE), (["B1W2", "B2W1"], ORANGE)]:
        r = p[(p.task == t) & p.test.isin(group)]
        ax.scatter(r.predicted, r.observed, s=34, marker=m, color=c, edgecolor="white", lw=.7, zorder=3, clip_on=False)
ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel="式（3）预测的 AUROC" if ZH else "Predicted AUROC",
       ylabel="实测的换人 AUROC" if ZH else "Observed transfer AUROC")
ax.legend([Line2D([], [], marker=m, color=MUTED, ls="", ms=5) for m in "o^D"], ["Lift", "Can", "Square"], loc="upper left",
          fontsize=8.5, handletextpad=.1, borderaxespad=.1, labelspacing=.25)
save(fig, "transfer")
