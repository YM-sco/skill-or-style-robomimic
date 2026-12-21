"""Save thinned Can hand paths of the 270 training demonstrations for the path figure.

    MH_ROOT=... python src/path_table.py           write results/audit/can_paths.csv

Every second step is kept. `var` is the local command variation: the norm of the third difference of the
six motion commands, averaged over five steps. Demonstrations are selected by training label, so held-out
trajectories are never read. The table stays local because raw trajectories are not redistributed here.
"""
import h5py
import numpy as np
import pandas as pd

from base import DATA, OUT, labels


def table():
    rows = []
    with h5py.File(DATA / "can/mh/low_dim.hdf5", "r") as f:
        for (task, demo), r in labels().items():
            if task != "can":
                continue
            g = f["data"][demo]
            p, a = g["obs/robot0_eef_pos"][:], g["actions"][:, :6].astype(float)
            v = np.linalg.norm(np.diff(a, 3, axis=0), axis=1)
            v = np.convolve(np.pad(np.r_[[v[0]] * 3, v], 2, mode="edge"), np.ones(5) / 5, "valid")
            keep = np.arange(0, len(p), 2)
            rows.append(pd.DataFrame(dict(op=r["level"][0].upper() + r["operator"][-1], demo=demo, step=keep,
                                          x=p[keep, 0], y=p[keep, 1], z=p[keep, 2], var=v[keep])))
    d = pd.concat(rows, ignore_index=True)
    assert d.demo.nunique() == 270 and (d.groupby("op").demo.nunique() == 45).all()
    return d.round({c: 3 for c in ["x", "y", "z", "var"]})


if __name__ == "__main__":
    (OUT / "audit").mkdir(exist_ok=True)
    table().to_csv(OUT / "audit" / "can_paths.csv", index=False)
