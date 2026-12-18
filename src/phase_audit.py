"""Audit Can phase regressions from saved training outputs without fitting a model."""
import argparse
import json
import math
from collections import Counter
from statistics import fmean

import numpy as np
from base import ROOT, check, read, save, verify


def collect():
    fits = []
    for r in read("regression"):
        if r["spec"] != "main" or r["sample"].startswith("drop_"):
            continue
        fits.append({k: r[k] for k in ("sample", "n", "ols", "huber",
                                       "scale", "coeff_ols", "coeff_huber")})
    people = {r["demo"]: r["level"][0].upper() + r["operator"][-1]
              for r in read("train_labels") if r["task"] == "can"}
    changes = {r["demo"]: int(r["changes"]) for r in read("features") if r["task"] == "can"}
    rows = []
    for r in read("phases"):
        if r["reason"] or r["dev"] != "0":
            continue
        d = r["demo"]
        check(int(r["single"]) == (changes[d] == 2), "inconsistent gripper event count")
        rows.append(dict(demo=d, operator=people[d], T=r["T"], t1=r["t1"], t2=r["t2"],
                         switches=changes[d]))
    return fits, rows


def audit(fits, rows):
    by_pair = {r["sample"]: r for r in fits}
    check(len(fits) == 5 and set(by_pair) == {"all", "B1W1", "B1W2", "B2W1", "B2W2"}, "fits")
    check(len(rows) == len({r["demo"] for r in rows}) == 258, "sample")
    for pair, fit in by_pair.items():
        group = [r for r in rows if pair == "all" or r["operator"] in (pair[:2], pair[2:])]
        check(len(group) == int(fit["n"]), "pair count")
        log_t = np.log([int(r["T"]) for r in group])
        y = np.array([math.log((int(r["t1"]) + 1) / (int(r["t2"]) - int(r["t1"]) + 1))
                      for r in group])
        tier = np.array([r["operator"][0] for r in group])
        x = np.column_stack([np.ones(len(group)), log_t-log_t.mean(), tier == "O", tier == "B"])
        if pair != "all":
            x = x[:, [0, 1, 3]]
        for method in ("ols", "huber"):
            beta = np.array(json.loads(fit["coeff_" + method]))
            check(np.isclose(float(fit[method]), beta[-1]), "coefficient")
            residual = y - x @ beta
            if method == "ols":
                mad = np.median(abs(residual - np.median(residual)))
                scale = 1.4826 * mad
                check(np.isclose(scale, float(fit["scale"])), "residual scale")
                weights = np.ones(len(group))
            else:
                weights = 1.345 / np.maximum(1.345, abs(residual) / float(fit["scale"]))
            check(np.max(np.abs(x.T @ (weights * residual))) / len(group) < 1e-7,
                  "estimating equation " + pair + " " + method)
        if pair == "all":
            for r, w in zip(group, weights):
                if "weight" in r:
                    check(math.isclose(float(r["weight"]), w, abs_tol=1e-8), "IRLS weight")
                r["weight"] = float(w)
    ranked = sorted(rows, key=lambda r: r["weight"])
    counts = Counter(r["operator"][0] for r in rows)
    check(set(counts.values()) == {86} and len(counts) == 3, "tier counts")
    cutoff = sum(int(r["switches"]) > 2 for r in rows)
    check(0 < cutoff < len(rows) and ranked[cutoff-1]["weight"] < ranked[cutoff]["weight"],
          "ambiguous low-weight boundary")
    summary = []
    for multiple in (False, True):
        sub = [r for r in ranked if (int(r["switches"]) > 2) == multiple]
        summary.append(dict(cycles="multiple" if multiple else "single", n=len(sub),
                            mean_weight=fmean(r["weight"] for r in sub),
                            bottom_k=cutoff, in_bottom_k=sum(r in ranked[:cutoff] for r in sub),
                            worse=sum(r["operator"][0] == "W" for r in sub),
                            okay=sum(r["operator"][0] == "O" for r in sub),
                            better=sum(r["operator"][0] == "B" for r in sub)))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="use published training summaries only")
    args = parser.parse_args()
    verify()
    if args.check:
        folder = ROOT / "reference/train"
        fits, rows = read("phase_by_pair", folder), read("phase_weights", folder)
        summary = audit(fits, rows)
        for generated, stored in zip(summary, read("phase_summary", folder), strict=True):
            for key, v in generated.items():
                check(str(v) == stored[key] or
                      (key == "mean_weight" and math.isclose(v, float(stored[key]), abs_tol=1e-8)),
                      "summary " + key)
    else:
        fits, rows = collect()
        summary = audit(fits, rows)
        save("phase_by_pair", fits)
        save("phase_weights", rows)
        save("phase_summary", summary)
    print("Can phase audit passed for the pooled fit and four operator pairs.", summary)
