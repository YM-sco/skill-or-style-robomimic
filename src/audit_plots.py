"""Draw the four paper figures from saved tables. No statistics are computed here beyond density curves.

    python src/audit_plots.py                      English PNG figures into assets/
    python src/audit_plots.py --lang zh --out DIR  Chinese PDF figures (needs the Heiti SC font)
"""
import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--lang", choices=["en", "zh"], default="en")
parser.add_argument("--out", type=Path, default=ROOT / "assets")
parser.add_argument("--format", choices=["png", "pdf"], default=None)
args = parser.parse_args()
ZH = args.lang == "zh"
FMT = args.format or ("pdf" if ZH else "png")
AUDIT, TRAIN = ROOT / "reference" / "audit", ROOT / "reference" / "train"
args.out.mkdir(parents=True, exist_ok=True)

TASKS, OPS, PAIRS = ["lift", "can", "square"], ["B1", "B2", "O1", "O2", "W1", "W2"], ["B1W1", "B2W2", "B1W2", "B2W1"]
INK, MUTED, GRID = "#1B1F27", "#6B7280", "#E6E8EC"
COLOR = {"B1": "#1f5fbf", "B2": "#5aa9e6", "O1": "#8A8F98", "O2": "#B4B8BF", "W1": "#d1495b", "W2": "#f0a04b"}
HOLD, FLIP = "#0b7a75", "#7b2d8b"
VIOLET = LinearSegmentedColormap.from_list("v", ["#E4DDFB", "#A68FF0", "#6a4ce2", "#36209a", "#130a45"])
mpl.rcParams.update({
    "font.family": ["Arial", "Heiti SC", "DejaVu Sans"] if ZH else ["Arial", "DejaVu Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": 7.6, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#A5ABB5", "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.major.size": 2.2, "xtick.major.width": .6,
    "ytick.major.size": 0, "axes.labelsize": 7.6, "xtick.labelsize": 7, "ytick.labelsize": 7.4, "legend.frameon": False})
tr = lambda zh, en: zh if ZH else en
pair = lambda p: p[:2] + "–" + p[2:]
TIER = {"B": tr("高档", "Better"), "O": tr("中档", "Okay"), "W": tr("低档", "Worse")}


def tint(c, a):
    return tuple(1 - a * (1 - v) for v in to_rgb(c))


def head(ax, letter, text, x=0, y=1.03):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
    ax.text(x, y, "     " + text, transform=ax.transAxes, fontsize=8, va="bottom")


def save(fig, name):
    fig.savefig(args.out / f"{name}.{FMT}", bbox_inches="tight", pad_inches=.02 if FMT == "pdf" else .1, dpi=450 if FMT == "pdf" else 240)
    plt.close(fig)


features = pd.read_csv(TRAIN / "features.csv").merge(pd.read_csv(TRAIN / "train_labels.csv"), on=["task", "demo"])
features["op"] = features.level.str[0].str.upper() + features.operator.str[-1]


def paths():
    """Every training demonstration of Can as a hand path, coloured by local command variation."""
    source = ROOT / "results" / "audit" / "can_paths.csv"
    if not source.exists():
        print("Skipped the path figure: run src/path_table.py first (needs the raw Can data).")
        return
    d = pd.read_csv(source)
    v3 = features[features.task == "can"].groupby("op").delta3.median()
    fig, axs = plt.subplots(2, 3, figsize=(6.5, 1.72), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.03, hspace=.04, left=0, right=.93, bottom=0, top=.92)
    clim = (0, float(np.quantile(d["var"], .97)))
    for o in OPS:
        ax = axs[int(o[1]) - 1, "BOW".index(o[0])]
        for _, g in d[d.op == o].groupby("demo"):
            u, z, c = (g.y + .25 * g.x).to_numpy(), (g.z + .22 * g.x).to_numpy(), g["var"].to_numpy()
            q = np.c_[u, z]
            ax.add_collection(LineCollection(np.stack([q[:-1], q[1:]], 1), array=c[1:], cmap=VIOLET, clim=clim, lw=.55, alpha=.75,
                                             capstyle="round", rasterized=True))
        ax.set(xlim=(-.55, .52), ylim=(.77, 1.24)); ax.axis("off")
        ax.text(.02, .93, o, transform=ax.transAxes, fontsize=10, fontweight="bold", va="top", color=COLOR[o] if o[0] != "O" else MUTED)
        ax.text(.02, .72, f"$V_3$ = {v3[o]:.2f}", transform=ax.transAxes, fontsize=7.2, va="top", color=MUTED)
    for j, k in enumerate("BOW"):
        axs[0, j].set_title(TIER[k], fontsize=8.6, pad=1)
    cax = fig.add_axes([.955, .14, .011, .62])
    cb = fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(*clim), VIOLET), cax=cax)
    cb.outline.set_visible(False); cb.set_ticks(clim, labels=[tr("平滑", "smooth"), tr("抖动", "jerky")]); cax.tick_params(size=0, labelsize=7.2, labelcolor=INK)
    save(fig, "paths")


def people():
    """Score distribution of each operator with the share kept by a top-half filter, and AUROC of each operator pair with its interval."""
    p = pd.read_csv(AUDIT / "pairs.csv").set_index(["task", "score"])
    ci = pd.read_csv(AUDIT / "pair_ci.csv").set_index(["task", "score", "pair"])
    keep = pd.read_csv(AUDIT / "retention.csv").query("score == 'V3'").set_index("task")
    fig = plt.figure(figsize=(6.5, 3.05))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.62, 1], hspace=.47, wspace=.27, left=.06, right=.955, top=.95, bottom=.1)
    for j, t in enumerate(TASKS):
        ax, x = fig.add_subplot(gs[0, j]), features[features.task == t]
        z = np.log(x.delta3)
        lo, hi = z.min() - .28, z.max() + .1
        grid, cut = np.linspace(lo, hi, 400), np.log(np.sort(x.delta3)[len(x) // 2 - 1:len(x) // 2 + 1]).mean()
        ax.axvspan(lo, cut, color="#F4F5F7", lw=0, zorder=0)
        ax.axvline(cut, color=MUTED, lw=.7, ls=(0, (3, 2)), zorder=30)
        for i, o in enumerate(OPS):
            y0, k = 5 - i, gaussian_kde(np.log(x[x.op == o].delta3))(grid)
            k = k / k.max() * 1.25
            ax.fill_between(grid, y0, y0 + k, color=tint(COLOR[o], .22), lw=0, zorder=2 * i + 1)
            ax.fill_between(grid, y0, y0 + k, where=grid <= cut, color=tint(COLOR[o], .85), lw=0, zorder=2 * i + 1)
            ax.plot(grid, y0 + k, color="white", lw=1.6, zorder=2 * i + 1); ax.plot(grid, y0 + k, color=COLOR[o], lw=.9, zorder=2 * i + 2)
            ax.text(hi + .03 * (hi - lo), y0 + .06, f"{keep.loc[t, o]:.0%}", ha="left", va="bottom", fontsize=7.4, zorder=40,
                    fontweight="bold" if t == "square" and o in ("B1", "W2") else "normal")
        ax.set(xlim=(lo, hi), ylim=(-.05, 6.45), yticks=[]); ax.spines["left"].set_visible(False)
        ax.text(hi + .03 * (hi - lo), 6.2, tr("保留", "kept"), ha="left", va="bottom", fontsize=7, color=MUTED)
        if j == 0:
            ax.set_yticks([5.25 - i for i in range(6)], OPS)
        tk = [v for v in (.1, .2, .5, 1, 2) if lo < np.log(v) < hi]
        ax.set_xticks(np.log(tk), [f"{v:g}" for v in tk])
        ax.set_title(t.title(), fontsize=8.8, pad=2, fontweight="bold")
        ax.set_xlabel(tr("原始 V₃（越靠左越平滑）", "Raw V₃ (left is smoother)"), labelpad=1)
        if j == 0:
            ax.text(-.11, 1.05, "a", transform=ax.transAxes, fontsize=9.5, fontweight="bold")
        ax = fig.add_subplot(gs[1, j])
        ax.axvspan(0, .5, color="#FBEDEF", lw=0, zorder=0)
        for i, q in enumerate(PAIRS):
            T, raw, nrm = (p.loc[(t, s), q] for s in ["T", "V3", "V3_norm"])
            if i:
                ax.axhline(i - .5, color=GRID, lw=.6, zorder=1)
            ax.plot([T, T], [i - .34, i + .34], color="#A5ABB5", lw=1.6, zorder=2, solid_capstyle="round")
            for k, v, dy, face in [("V3", raw, -.18, "white"), ("V3_norm", nrm, .2, INK)]:
                ax.plot(ci.loc[(t, k, q), ["lo", "hi"]], [i + dy] * 2, color=INK, lw=.8, zorder=3, clip_on=False)
                ax.scatter(v, i + dy, s=17, facecolor=face, edgecolor=INK, lw=.9, zorder=4, clip_on=False)
        ax.axvline(.5, color=MUTED, lw=.7, ls=(0, (3, 2)), zorder=2)
        ax.set(xlim=(0, 1.02), ylim=(3.6, -.6), xticks=[0, .5, 1], xticklabels=["0", "0.5", "1"], yticks=[])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("AUROC", labelpad=1)
        if j == 0:
            ax.set_yticks(range(4), [pair(q) for q in PAIRS])
            ax.text(-.11, 1.08, "b", transform=ax.transAxes, fontsize=9.5, fontweight="bold")
            ax.text(.02, 1.04, tr("← 次序颠倒", "← reversed"), transform=ax.transAxes, fontsize=7, color="#b23a4b", va="bottom")
    fig.legend([Line2D([], [], marker="o", mfc="white", mec=INK, ls="", ms=4.8), Line2D([], [], marker="o", color=INK, ls="", ms=4.8),
                Line2D([], [], marker="|", color="#A5ABB5", ls="", ms=7, mew=1.8)],
               [tr("原始平滑度", "Raw smoothness"), tr("归一化平滑度", "Normalised smoothness"), tr("时长", "Duration")], ncol=3,
               loc="lower center", bbox_to_anchor=(.52, -.095), handletextpad=.1, columnspacing=1.8, fontsize=7.6)
    save(fig, "people")


def flow():
    """Who is compared as the duration window narrows, and what that alone does to the AUROC."""
    b = pd.read_csv(AUDIT / "bands.csv").query("score == 'position3'")
    order = ["B1W2", "B2W2", "B1W1", "B2W1"]
    fill = {"B2W1": "#4b38b3", "B1W1": "#A9A3D6", "B2W2": "#C9C5E6", "B1W2": "#E3E1F2"}
    fig = plt.figure(figsize=(6.5, 1.88))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=.1, wspace=.14, left=.07, right=.985, top=.92, bottom=.1)
    for j, t in enumerate(["can", "square"]):
        r = b[b.task == t].reset_index(drop=True)
        ax, ay, w = fig.add_subplot(gs[0, j]), fig.add_subplot(gs[1, j]), .085
        s, base = np.linspace(0, 1, 40), np.zeros(4)
        e = s * s * (3 - 2 * s)
        for q in order:
            v = r["w_" + q].to_numpy()
            for i in range(3):
                xs = i + w + s * (1 - 2 * w)
                ax.fill_between(xs, base[i] + e * (base[i + 1] - base[i]), base[i] + v[i] + e * (base[i + 1] + v[i + 1] - base[i] - v[i]),
                                color=tint(fill[q], .55), lw=0)
            ax.bar(range(4), v, 2 * w, bottom=base, color=fill[q], edgecolor="white", lw=.6, zorder=3)
            if j == 0:
                ax.text(-.14, .5 * v[0] + base[0], pair(q), ha="right", va="center", fontsize=7.2,
                        fontweight="bold" if q == "B2W1" else "normal", color=fill[q] if q == "B2W1" else MUTED)
            if q == "B2W1":
                for i in range(4):
                    ax.text(i + (.13 if i < 3 else -.13), base[i] + v[i] / 2, f"{v[i]:.0%}", ha="left" if i < 3 else "right", va="center",
                            fontsize=8, fontweight="bold", color="white" if i else fill[q], zorder=5)
            base = base + v
        ax.set(xlim=(-.12, 3.12), ylim=(0, 1)); ax.axis("off")
        ax.set_title(t.title(), fontsize=8.8, fontweight="bold", pad=3)
        comp = r.auroc.iloc[0] + r.composition
        ay.axhline(.5, color=MUTED, lw=.7, ls=(0, (3, 2)))
        ay.plot(range(4), comp, color="#4b38b3", lw=5.5, alpha=.28, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        ay.plot(range(4), r.auroc, color=INK, lw=1.1, marker="o", ms=4, mec="white", mew=.6, zorder=4)
        for i, v in enumerate(r.auroc):
            ay.text(i, v + .085, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
        ay.set(xlim=(-.12, 3.12), ylim=(.33, 1.12), yticks=[.5, 1], yticklabels=["0.5", "1"] if j == 0 else ["", ""])
        ay.set_xticks(range(4), [tr("全部时长", "All") if v.lo == 0 else tr(f"{v.lo}–{v.hi} 步", f"{v.lo}–{v.hi} steps") for v in r.itertuples()])
        ay.tick_params(axis="x", length=0, labelcolor=INK, labelsize=7.4)
        ay.spines["left"].set_visible(False)
        if j == 0:
            ay.set_ylabel("AUROC", labelpad=1)
    fig.legend([Line2D([], [], color=INK, lw=1.1, marker="o", ms=4), Line2D([], [], color="#4b38b3", lw=5.5, alpha=.28)],
               [tr("实际 AUROC", "Observed AUROC"), tr("只改变比较的人时的 AUROC", "AUROC if only the people compared change")], ncol=2,
               loc="lower center", bbox_to_anchor=(.52, -.15), columnspacing=2, fontsize=7.6)
    save(fig, "flow")


def geometry():
    """Operators in the discriminant plane of Square, and calculated against observed transfer for all tasks."""
    d = pd.read_csv(AUDIT / "plane.csv").query("task == 'square'")
    p = pd.read_csv(AUDIT / "predicted_transfer.csv")
    m = d.groupby("op")[["tier_axis", "person_axis"]].mean()
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 1.98), gridspec_kw=dict(width_ratios=[1, 1, .92]))
    fig.subplots_adjust(wspace=.19, left=.03, right=.985, top=.88, bottom=.17)
    for ax, col, prs, letter, name in [(axs[0], HOLD, [("B1", "W1"), ("B2", "W2")], "a", tr("方向一致：换人后仍有效", "Aligned: transfer holds")),
                                       (axs[1], FLIP, [("B1", "W2"), ("B2", "W1")], "b", tr("方向相反：换人后颠倒", "Opposed: transfer reverses"))]:
        for o in ["W1", "W2", "B1", "B2"]:
            z = d[d.op == o][["tier_axis", "person_axis"]].to_numpy()
            val, vec = np.linalg.eigh(np.cov(z.T))
            ax.add_patch(Ellipse(tuple(m.loc[o]), *(3 * np.sqrt(val)), angle=np.degrees(np.arctan2(vec[1, 0], vec[0, 0])), color=COLOR[o], alpha=.16, lw=0, zorder=1))
            ax.scatter(*z.T, s=3, color=COLOR[o], alpha=.8, lw=0, zorder=2)
        for u, v in prs:
            ax.annotate("", tuple(m.loc[u]), tuple(m.loc[v]), arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.42", color="white", lw=3.4, shrinkA=0, shrinkB=0), zorder=5)
            ax.annotate("", tuple(m.loc[u]), tuple(m.loc[v]), arrowprops=dict(arrowstyle="-|>,head_width=.2,head_length=.4", color=col, lw=1.8, shrinkA=0, shrinkB=0), zorder=6)
        for o, (dx, dy) in {"B1": (.55, 1.25), "B2": (.5, -1.75), "W1": (-.5, 1.75), "W2": (-.6, -1.75)}.items():
            ax.text(m.loc[o, "tier_axis"] + dx, m.loc[o, "person_axis"] + dy, o, fontsize=8.4, fontweight="bold", color=COLOR[o], ha="center", va="center", zorder=8,
                    path_effects=[mpl.patheffects.withStroke(linewidth=2, foreground="white")])
        ax.set(xlim=(-6.5, 6.9), ylim=(-5.1, 5.3), xticks=[], yticks=[])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(tr("档位差异 →", "Tier difference →"), labelpad=2)
        if letter == "a":
            ax.set_ylabel(tr("个人差异 →", "Personal difference →"), labelpad=1)
        head(ax, letter, name)
    ax = axs[2]
    ax.axvspan(0, .5, ymax=.5, color=tint(FLIP, .09), lw=0); ax.axvspan(.5, 1, ymin=.5, color=tint(HOLD, .09), lw=0)
    ax.plot([0, 1], [0, 1], color="#A5ABB5", lw=.8, zorder=1)
    for t, mk in zip(TASKS, "o^D"):
        for prs, c in [(["B1W1", "B2W2"], HOLD), (["B1W2", "B2W1"], FLIP)]:
            r = p[(p.task == t) & p.test.isin(prs)]
            ax.scatter(r.predicted, r.observed, s=27, marker=mk, color=c, edgecolor="white", lw=.6, zorder=3, clip_on=False)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1], xticklabels=["0", "0.5", "1"], yticklabels=["0", "0.5", "1"])
    ax.set_xlabel(tr("式（3）计算的 AUROC", "AUROC from Eq. (3)"), labelpad=1); ax.set_ylabel(tr("实测 AUROC", "Observed AUROC"), labelpad=3)
    ax.legend([Line2D([], [], marker=k, color=MUTED, ls="", ms=4) for k in "o^D"], ["Lift", "Can", "Square"], loc="upper left", fontsize=7.2,
              handletextpad=.1, borderaxespad=.1, labelspacing=.25)
    head(ax, "c", tr("12 次测试的计算与实测", "All 12 transfer tests"))
    save(fig, "geometry")


import matplotlib.patheffects  # noqa: E402,F401  (used as mpl.patheffects)

for draw in (paths, people, flow, geometry):
    draw()
