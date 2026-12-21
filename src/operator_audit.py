"""Operator audit of demonstration scores. Exploratory, training demonstrations only.

Asks how much of a score's tier AUROC depends on which operators are compared.
Nothing here reads the held-out demonstrations.

    python src/operator_audit.py          use results/, write results/audit/
    python src/operator_audit.py --check  use reference/train/, compare with reference/audit/
"""
import argparse
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import f as fdist, norm

from base import OUT, ROOT, X as FIVE, verify

IN = OUT
REFERENCE = ROOT / "reference" / "audit"
TASKS = ["lift", "can", "square"]
PAIRS = [("B1", "W1"), ("B2", "W2"), ("B1", "W2"), ("B2", "W1")]
SCORES = ["T", "V3", "V3_norm", "position3"]
BANDS = {"can": [(0, 9999), (120, 220), (130, 190), (140, 175)],
         "square": [(0, 9999), (150, 300), (180, 260), (200, 240)]}


def auc(a, b):
    """P(a > b) + P(a = b) / 2 over all cross pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.mean((a[:, None] > b) + .5 * (a[:, None] == b)))


def load():
    d = pd.read_csv(IN / "features.csv").merge(pd.read_csv(IN / "train_labels.csv"), on=["task", "demo"])
    d["op"] = d.level.str[0].str.upper() + d.operator.str[-1]
    d["tier"] = d.op.str[0]
    d["V3"] = d.delta3
    d["V3_norm"] = d.delta3 / d.amplitude
    assert len(d) == 810 and (d.groupby(["task", "op"]).size() == 45).all()
    return d


def pairs(d):
    rows = []
    for t, k in product(TASKS, SCORES):
        g = {o: -x[k].to_numpy() for o, x in d[d.task == t].groupby("op")}
        r = {p + q: auc(g[p], g[q]) for p, q in PAIRS}
        pooled = auc(np.r_[g["B1"], g["B2"]], np.r_[g["W1"], g["W2"]])
        assert abs(pooled - np.mean(list(r.values()))) < 1e-12
        rows.append(dict(task=t, score=k, pooled=pooled, **r, below_half=sum(v < .5 for v in r.values()),
                         B1_vs_B2=auc(g["B1"], g["B2"]), O1_vs_O2=auc(g["O1"], g["O2"]), W1_vs_W2=auc(g["W1"], g["W2"])))
    return pd.DataFrame(rows)


def normalisations(d):
    """Sensitivity of the pair pattern to how command variation is scaled. Amplitude is scored larger = better."""
    x = d.assign(V1=d.delta1, V1_norm=d.delta1 / d.amplitude, V3_over_V1=d.delta3 / d.delta1, amplitude_larger=-d.amplitude)
    rows = []
    for t, k in product(TASKS, ["V1", "V1_norm", "V3_over_V1", "amplitude_larger"]):
        g = {o: -u[k].to_numpy() for o, u in x[x.task == t].groupby("op")}
        r = {p + q: auc(g[p], g[q]) for p, q in PAIRS}
        rows.append(dict(task=t, score=k, pooled=np.mean(list(r.values())), **r, below_half=sum(v < .5 for v in r.values())))
    return pd.DataFrame(rows)


def pair_ci(d, reps=2000):
    """Percentile bootstrap over demonstrations, conditional on the four people."""
    rng, rows = np.random.default_rng(0), []
    for t, k in product(TASKS, ["T", "V3", "V3_norm"]):
        g = {o: -x[k].to_numpy() for o, x in d[d.task == t].groupby("op")}
        draws = []
        for _ in range(reps):
            h = {o: rng.choice(g[o], 45) for o in ("B1", "B2", "W1", "W2")}
            draws.append([auc(h[p], h[q]) for p, q in PAIRS])
        draws = np.c_[np.array(draws), np.mean(draws, axis=1)]
        for name, col in zip([p + q for p, q in PAIRS] + ["pooled"], draws.T):
            rows.append(dict(task=t, score=k, pair=name, lo=np.quantile(col, .025), hi=np.quantile(col, .975)))
    return pd.DataFrame(rows)


def nested(d):
    """Balanced nested ANOVA on the log score: tier, operator within tier, demonstration."""
    rows = []
    for t, k in product(TASKS, ["T", "V3", "V3_norm"]):
        x = d[d.task == t].assign(z=lambda u: np.log(u[k]))
        m, n = x.z.mean(), 45
        mt, mo = x.groupby("tier").z.mean(), x.groupby("op").z.mean()
        st = 2 * n * ((mt - m) ** 2).sum()
        so = n * sum((v - mt[o[0]]) ** 2 for o, v in mo.items())
        se = ((x.z - x.op.map(mo)) ** 2).sum()
        total = ((x.z - m) ** 2).sum()
        assert abs(st + so + se - total) < 1e-8
        f_op, f_demo = (st / 2) / (so / 3), (st / 2) / (se / 264)
        rows.append(dict(task=t, score=k, share_tier=st / total, share_operator=so / total, share_demo=se / total,
                         F_operator=f_op, p_operator=fdist.sf(f_op, 2, 3), F_demo=f_demo, p_demo=fdist.sf(f_demo, 2, 264)))
    return pd.DataFrame(rows)


def bands(d):
    """AUROC = sum of pair weights times pair AUROCs; split the change into composition and within-pair parts."""
    rows = []
    for t, k in product(BANDS, ["position3", "V3", "V3_norm", "T"]):
        x, base = d[(d.task == t) & d.tier.isin(["B", "W"])], None
        for lo, hi in BANDS[t]:
            g = {o: -x[(x.op == o) & x["T"].between(lo, hi)][k].to_numpy() for o in ("B1", "B2", "W1", "W2")}
            n = {o: len(v) for o, v in g.items()}
            w = {p + q: n[p] * n[q] / ((n["B1"] + n["B2"]) * (n["W1"] + n["W2"])) for p, q in PAIRS}
            a = {p + q: auc(g[p], g[q]) if n[p] * n[q] else np.nan for p, q in PAIRS}
            total = sum(w[j] * a[j] for j in w if w[j])
            assert abs(total - auc(np.r_[g["B1"], g["B2"]], np.r_[g["W1"], g["W2"]])) < 1e-12
            base = base or (total, w, a)
            comp = sum((w[j] - base[1][j]) * base[2][j] for j in w)
            within = sum(w[j] * (a[j] - base[2][j]) for j in w if w[j])
            assert abs(total - base[0] - comp - within) < 1e-12
            rows.append(dict(task=t, score=k, lo=lo, hi=hi, **n, auroc=total, change=total - base[0], composition=comp,
                             within=within, **{"w_" + j: v for j, v in w.items()}, **{"a_" + j: v for j, v in a.items()}))
    return pd.DataFrame(rows)


def geometry(d):
    """Inner products of operator mean differences, features scaled by pooled within-operator SD."""
    tr, rows = pd.read_csv(IN / "transfer.csv").query("kind == 'strict'").set_index(["task", "pair"]), []
    for t in TASKS:
        g = {o: x[FIVE].to_numpy() for o, x in d[d.task == t].groupby("op") if o[0] != "O"}
        cov = sum(np.cov(v.T) for v in g.values()) / 4
        s = np.sqrt(np.diag(cov))
        m = {o: v.mean(0) for o, v in g.items()}
        for name, A in [("diagonal", np.diag(1 / s ** 2)), ("lda", np.linalg.inv(cov))]:
            delta = (m["B1"] + m["B2"] - m["W1"] - m["W2"]) / 2
            b, w = (m["B1"] - m["B2"]) / 2, (m["W1"] - m["W2"]) / 2
            q = lambda u, v: float(u @ A @ v)
            same = q(m["B1"] - m["W1"], m["B2"] - m["W2"])
            cross = q(m["B1"] - m["W2"], m["B2"] - m["W1"])
            assert np.isclose(same, q(delta, delta) - q(b - w, b - w)) and np.isclose(cross, q(delta, delta) - q(b + w, b + w))
            rows.append(dict(task=t, metric=name, tier=q(delta, delta), b_minus_w=q(b - w, b - w), b_plus_w=q(b + w, b + w),
                             same=same, cross=cross, **{p + q_: tr.loc[(t, p + q_), "unseen"] for p, q_ in PAIRS}))
    return pd.DataFrame(rows)


def predicted_transfer(d):
    """AUROC of a shared-covariance Gaussian discriminant trained on one pair and tested on the complementary pair."""
    tr, rows = pd.read_csv(IN / "transfer.csv").query("kind == 'strict'").set_index(["task", "pair"]), []
    other = {"B1": "B2", "B2": "B1", "W1": "W2", "W2": "W1"}
    for t in TASKS:
        g = {o: x[FIVE].to_numpy() for o, x in d[d.task == t].groupby("op") if o[0] != "O"}
        A = np.linalg.inv(sum(np.cov(v.T) for v in g.values()) / 4)
        m = {o: v.mean(0) for o, v in g.items()}
        for p, q in PAIRS:
            test, train = m[p] - m[q], m[other[p]] - m[other[q]]
            rows.append(dict(task=t, test=p + q, train=other[p] + other[q], observed=tr.loc[(t, p + q), "unseen"],
                             predicted=norm.cdf(test @ A @ train / np.sqrt(2 * train @ A @ train))))
    return pd.DataFrame(rows)


def plane(d):
    """Whitened demonstrations projected on the plane spanned by the tier difference and b + w.

    Both cross-pair difference vectors, delta + (b + w) and delta - (b + w), lie exactly in this plane.
    """
    rows = []
    for t in TASKS:
        x = d[(d.task == t) & (d.tier != "O")]
        g = {o: u[FIVE].to_numpy() for o, u in x.groupby("op")}
        A = np.linalg.inv(sum(np.cov(v.T) for v in g.values()) / 4)
        m = {o: v.mean(0) for o, v in g.items()}
        delta, bw = (m["B1"] + m["B2"] - m["W1"] - m["W2"]) / 2, (m["B1"] - m["B2"] + m["W1"] - m["W2"]) / 2
        e1 = delta / np.sqrt(delta @ A @ delta)
        e2 = bw - (bw @ A @ e1) * e1
        e2 /= np.sqrt(e2 @ A @ e2)
        z = (x[FIVE].to_numpy() - np.mean(list(m.values()), axis=0)) @ A @ np.c_[e1, e2]
        rows.append(pd.DataFrame(dict(task=t, op=x.op.to_numpy(), tier_axis=z[:, 0], person_axis=z[:, 1])))
    return pd.concat(rows, ignore_index=True)


def retention(d, keep=.5):
    rows = []
    for t, k in product(TASKS, ["V3", "V3_norm", "T"]):
        x = d[d.task == t]
        s = x.nsmallest(int(len(x) * keep), k, keep="first")
        rows.append(dict(task=t, score=k, **{o: (s.op == o).sum() / 45 for o in ["B1", "B2", "O1", "O2", "W1", "W2"]}))
    return pd.DataFrame(rows)


def huber(X, y, c=1.345):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    ols, scale = beta.copy(), 1.4826 * np.median(abs(e - np.median(e)))
    for _ in range(2000):
        w = c / np.maximum(c, abs(y - X @ beta) / scale)
        new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * y))
        if np.max(abs(new - beta)) < 1e-11:
            break
        beta = new
    return ols, new


def phase(reps=2000):
    p = pd.read_csv(IN / "phase_weights.csv")
    p["y"] = np.log((p.t1 + 1) / (p.t2 - p.t1 + 1))
    saved = pd.read_csv(IN / "phase_by_pair.csv").set_index("sample")
    rng, rows = np.random.default_rng(0), []

    def contrast(x, b):
        lt = np.log(x["T"].to_numpy(float))
        return [u[-1] for u in huber(np.c_[np.ones(len(x)), lt - lt.mean(), x.operator == b], x.y.to_numpy())]

    for b, w in PAIRS:
        x = p[p.operator.isin([b, w])]
        full = contrast(x, b)
        assert np.allclose(full, saved.loc[b + w, ["ols", "huber"]].astype(float), atol=1e-6)
        tb, tw = x[x.operator == b]["T"], x[x.operator == w]["T"]
        lo, hi = max(tb.min(), tw.min()), min(tb.max(), tw.max())
        r = dict(pair=b + w, lo=lo, hi=hi, n_better=int(tb.between(lo, hi).sum()), n_worse=int(tw.between(lo, hi).sum()),
                 ols=full[0], huber=full[1], raw_auroc=auc(x[x.operator == b].y, x[x.operator == w].y))
        if min(r["n_better"], r["n_worse"]) >= 10:
            s = x[x["T"].between(lo, hi)]
            r["ols_overlap"], r["huber_overlap"] = contrast(s, b)
            B, W = s[s.operator == b], s[s.operator == w]
            z = np.array([contrast(pd.concat([B.sample(len(B), replace=True, random_state=rng),
                                              W.sample(len(W), replace=True, random_state=rng)]), b) for _ in range(reps)])
            for j, name in enumerate(["ols", "huber"]):
                r[name + "_lo"], r[name + "_hi"] = np.quantile(z[:, j], [.025, .975])
        rows.append(r)
    for a, b in [("B1", "B2"), ("O1", "O2"), ("W1", "W2")]:      # same-tier placebo contrasts
        x = p[p.operator.isin([a, b])]
        full = contrast(x, a)
        ta, tb = x[x.operator == a]["T"], x[x.operator == b]["T"]
        lo, hi = max(ta.min(), tb.min()), min(ta.max(), tb.max())
        rows.append(dict(pair=a + b, lo=lo, hi=hi, n_better=int(ta.between(lo, hi).sum()), n_worse=int(tb.between(lo, hi).sum()),
                         ols=full[0], huber=full[1], raw_auroc=auc(x[x.operator == a].y, x[x.operator == b].y),
                         **dict(zip(["ols_overlap", "huber_overlap"], contrast(x[x["T"].between(lo, hi)], a)))))
    return pd.DataFrame(rows)


def tables():
    d = load()
    return dict(pairs=pairs(d), normalisations=normalisations(d), pair_ci=pair_ci(d), nested=nested(d), bands=bands(d),
                geometry=geometry(d), predicted_transfer=predicted_transfer(d), plane=plane(d), retention=retention(d), phase_overlap=phase())


def compare(name, table):
    """Numeric agreement with the archived table, within floating-point tolerance."""
    saved = pd.read_csv(REFERENCE / (name + ".csv"))
    pd.testing.assert_frame_equal(table.reset_index(drop=True), saved, check_dtype=False, rtol=1e-6, atol=1e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="use archived training tables only")
    args = parser.parse_args()
    verify()
    if args.check:
        IN = ROOT / "reference" / "train"
    found = tables()
    if not args.check:
        (OUT / "audit").mkdir(exist_ok=True)
    for name, table in found.items():
        if not args.check:
            table.to_csv(OUT / "audit" / (name + ".csv"), index=False)
        compare(name, table)
    print(f"Operator audit passed. All {len(found)} tables match reference/audit.")
